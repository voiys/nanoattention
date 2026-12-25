#!/usr/bin/env python3
"""OpenAI-compatible HTTP chat adapter for LFM3 / LFM3-VL (+ Tree-DFlash2) on `nano session`.

Pure Python 3 stdlib only (no transformers, tokenizers, jinja2, numpy, or requests).
Reuses `codegraff_adapter` (HTTP server, validation, errors) and `qwen4_adapter`
(StreamingNativeSession, SIGUSR1 soft cancel, FIFO request serialization, live
`<think>` / `<tool_call>` SSE splitter, sampling & stop-sequence parsing).

Key LFM3 contracts:
- Pure-stdlib ByteLevel BPE tokenizer mirroring `src/mega/tokenizer.zig`
  (Llama 3 split regex with Unicode White_Space, added-token splitting,
  `ignore_merges`, lowest-rank leftmost BPE tie-breaking).
- Exact chat template matching `chat_template.jinja` and `src/mega/lfm3.zig`
  (`<|startoftext|>`, `<|im_start|>role\\n...<|im_end|>\\n`, `<think>`/`</think>`,
  `<tools>`, `<tool_call><function=...><parameter=...>`, `<tool_response>`, and
  `<|vision_start|><|image|><|vision_end|>`).
- Multimodal `session.zig` contract: each image emits one `<|image|>` placeholder
  (token ID 125030 on LFM3-VL) and passes its source in `request["images"]`
  (`data:...;base64,...`, `file://`, local path, or `http(s)://`) plus
  `max_image_tokens`. `session.zig` expands each placeholder in-place to
  `image_token_counts[k]` copies; the adapter tracks those expanded IDs and
  image byte SHA-256 digests so multi-turn prefix reuse (`reset: false`) stays
  exact and resets cleanly whenever earlier image bytes change.
- Tree-DFlash2 drafting is configured on `nano session` argv via
  `--draft DRAFT_DIR --tree --tree-nodes K` (omitted from per-request JSON so
  unknown fields are never sent). Cartridge caching is kept disabled when
  drafting; live in-memory session prefix reuse stays active.
"""
import argparse
import base64
import binascii
from collections import OrderedDict
import copy
import hashlib
import heapq
import http.client
import io
import json
import math
import os
from pathlib import Path
import queue
import re
import signal
import stat
import sys
import tempfile
import threading
import time
import unicodedata
from urllib.parse import unquote, urlparse
import uuid

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import codegraff_adapter as base
from codegraff_adapter import AdapterError, AdapterServer, Handler
from coding_multiturn import ProtocolError
import qwen4_adapter as q4
import qwen4_tool_protocol as proto

TEXT_MODEL_ALIASES = ("lfm3", "lfm3-1.7b")
VISION_MODEL_ALIASES = ("lfm3", "lfm3-vl", "lfm3-vl-2b")
MODEL_ALIASES = ("lfm3", "lfm3-1.7b", "lfm3-vl", "lfm3-vl-2b")
DEFAULT_KNOBS = "lfm3"
DEFAULT_CONTEXT = 8192
DEFAULT_TREE_NODES = 7
DEFAULT_MAX_IMAGE_TOKENS = 1024
LOW_DETAIL_MAX_IMAGE_TOKENS = 256
MAX_BODY = 64 * 1024 * 1024  # Matches session.zig max_line_bytes for base64 images.
_IMAGE_HASH_CHUNK = 65536
_ASCII_WHITESPACE_TABLE = str.maketrans("", "", " \t\r\n\f\v")
DEFAULT_IMAGE_TOKEN_ID = 125030
DEFAULT_EOS_TOKEN_ID = 124900

BOS_TOKEN = "<|startoftext|>"
IM_START = "<|im_start|>"
IM_END = proto.IM_END
ENDOFTEXT = proto.ENDOFTEXT
THINK_OPEN = proto.THINK_OPEN
THINK_CLOSE = proto.THINK_CLOSE
VISION_START = "<|vision_start|>"
VISION_END = "<|vision_end|>"
IMAGE_PLACEHOLDER = "<|image|>"
VIDEO_PLACEHOLDER = "<|video|>"
CFM_TAG = "CONTINUE_FINAL_MESSAGE_TAG "

SENTINEL = "\x00lfm3-recorded-{}\x00"
WRAPPER = f"{IM_START}assistant\n{THINK_OPEN}{THINK_CLOSE}{{}}{IM_END}\n"

# Exact PropList.txt White_Space set used by Oniguruma's `\s` and src/mega/unicode_tables.zig.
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


def _build_byte_level_tables():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    u2b = {chr(c): b for b, c in zip(bs, cs)}
    return b2u, u2b


_BYTE_TO_UNICODE, _UNICODE_TO_BYTE = _build_byte_level_tables()


def _byte_level_decode(token_str):
    """Map a ByteLevel vocab string to raw bytes, falling back to UTF-8 if outside byte alphabet."""
    out = bytearray()
    for ch in token_str:
        b = _UNICODE_TO_BYTE.get(ch)
        if b is None:
            return token_str.encode("utf-8"), False
        out.append(b)
    return bytes(out), True


def _llama3_piece_end(text, i):
    """Match Llama 3 / LFM3 Split regex at index `i`, mirroring `src/mega/tokenizer.zig:pieceEnd`."""
    n = len(text)
    c0 = text[i]
    k0 = _char_class(c0)
    j1 = i + 1

    # (?i:'s|'t|'re|'ve|'m|'ll|'d) — including U+017F (long s) folding to 's'.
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
    """Pure-stdlib ByteLevel BPE tokenizer matching LFM3's `tokenizer.json` and `tokenizer.zig`."""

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
        self.raw_vocab = raw_vocab          # bytes -> id (model tokens in byte alphabet)
        self.merges = merges_by_pair        # (left_id << 32) | right_id -> (rank, merged_id)
        self.byte_ids = byte_ids            # list[256] of int | None
        self.id_to_bytes = id_to_bytes      # dict[int, bytes]
        self.special_ids = special_ids      # set[int]
        self.ignore_merges = bool(ignore_merges)
        self.added_map = {t["content"]: t["id"] for t in added_tokens}
        self._non_norm_tokens = [t for t in added_tokens if not t["normalized"]]
        self._norm_tokens = [t for t in added_tokens if t["normalized"]]
        self._non_norm_re = _compile_added_regex(self._non_norm_tokens)
        self._norm_re = _compile_added_regex(self._norm_tokens)
        self._bpe_cache = OrderedDict()
        self._cache_limit = max(0, int(cache_limit))
        self.vocab_size = (max(id_to_bytes) + 1) if id_to_bytes else 0

    @classmethod
    def from_file(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        normalizer = data.get("normalizer")
        if normalizer is not None:
            raise AdapterError(f"unsupported tokenizer normalizer: {normalizer}", 500)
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
            if len(steps) != 2 or steps[0].get("type") != "Split" or steps[1].get("type") != "ByteLevel":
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
            # Match tokenizer.zig: a repeated pair takes its later rank.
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
                    raise AdapterError(f"added token {content!r}: {flag}=true is not supported", 500)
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

        syms = []
        byte_ids = self.byte_ids
        for b in word_bytes:
            bid = byte_ids[b]
            if bid is not None:
                syms.append(bid)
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
                self._encode_pretokenized(text[pos:match.start()], out)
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
                self._encode_normalized(text[pos:match.start()], out)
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


# ---- LFM3 chat template rendering ----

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
        raise AdapterError(
            f"Tool reference '{name}' not found in available tools"
        )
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


def render_lfm3_prompt(
    messages,
    *,
    tools=None,
    add_generation_prompt=True,
    enable_thinking=False,
    preserve_thinking=False,
):
    """Render OpenAI messages/tools exactly like `LFM3-1.7B-MLX-4bit/chat_template.jinja`."""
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
            is_dyn = bool(fn.get("defer_loading") or tool.get("defer_loading"))
            if not is_dyn:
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
                        f"<tool_response>\n<additional_tools>\n{_render_tool_list_block(src)}\n</additional_tools>\n</tool_response>"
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


# ---- Multimodal normalization & image fingerprinting ----

def is_loopback_host(host):
    return isinstance(host, str) and host.strip().lower() in ("127.0.0.1", "::1", "localhost")


def resolve_api_key(host, env=None):
    source = os.environ if env is None else env
    if is_loopback_host(host):
        return source.get("NANOATTENTION_API_KEY", "local")
    key = source.get("NANOATTENTION_API_KEY", "").strip()
    if not key or key == "local":
        raise ValueError(
            "non-loopback bind requires NANOATTENTION_API_KEY to be explicitly set "
            "to a non-empty value != 'local'"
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


def _decode_data_uri_base64(trimmed):
    comma = trimmed.find(",")
    if comma < 0:
        raise AdapterError("malformed image data URI")
    params = [p.strip().lower() for p in trimmed[5:comma].split(";")]
    if "base64" not in params:
        raise AdapterError("image data URI must be base64-encoded")
    raw_b64 = trimmed[comma + 1 :]
    if not raw_b64.isascii():
        raise AdapterError("invalid base64 image payload")
    cleaned = raw_b64.translate(_ASCII_WHITESPACE_TABLE)
    if not cleaned:
        raise AdapterError("invalid base64 image payload")
    try:
        return base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError, TypeError):
        raise AdapterError("invalid base64 image payload")


def _classify_image_url(url):
    """Validate lowercase scheme matching `inkling_vision.zig` and return ('data'|'remote'|'file'|'path', trimmed)."""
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


def _check_image_policy(url, *, allow_local=True, allow_remote=True):
    kind, trimmed = _classify_image_url(url)
    if kind == "remote" and not allow_remote:
        raise AdapterError(
            "remote http(s) image URLs are disabled on non-loopback bind (pass --allow-remote-images)",
            400,
        )
    if kind in ("file", "path") and not allow_local:
        raise AdapterError(
            "local/file:// image inputs are disabled on non-loopback bind (pass --allow-local-images)",
            400,
        )
    return kind, trimmed


def _image_fingerprint(url, *, allow_local=True, allow_remote=True, max_bytes=base.MAX_BODY):
    """Hash actual image bytes (for data: URIs and local/file:// paths) or URL string for http(s)."""
    kind, trimmed = _check_image_policy(url, allow_local=allow_local, allow_remote=allow_remote)
    if kind == "data":
        return hashlib.sha256(_decode_data_uri_base64(trimmed)).hexdigest()
    if kind == "remote":
        return hashlib.sha256(trimmed.encode("utf-8")).hexdigest()
    fs_path = _file_uri_to_path(trimmed) if kind == "file" else trimmed
    p = Path(fs_path)
    try:
        st = p.stat()
    except OSError:
        raise AdapterError("image file is not accessible")
    if not stat.S_ISREG(st.st_mode):
        raise AdapterError("image path must be a regular file")
    if st.st_size > max_bytes:
        raise AdapterError("image file exceeds size limit")
    hasher = hashlib.sha256()
    total = 0
    try:
        with p.open("rb") as fh:
            while True:
                chunk = fh.read(_IMAGE_HASH_CHUNK)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise AdapterError("image file exceeds size limit")
                hasher.update(chunk)
    except OSError:
        raise AdapterError("failed to read image file")
    return hasher.hexdigest()


def _normalize_lfm3_content(value, role):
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
            norm_part = base._normalize_image_part(item)
            kind, trimmed_url = _classify_image_url(norm_part["image_url"]["url"])
            if kind == "data":
                _decode_data_uri_base64(trimmed_url)
            norm_part["image_url"]["url"] = trimmed_url
            parts.append(norm_part)
            has_non_text = True
        else:
            raise AdapterError(f"unsupported message content part type: {ptype!r}")
    if not has_non_text:
        # Match chat_template.jinja: concatenate adjacent text parts without inserting "\n".
        return "".join(p["text"] for p in parts)
    return parts


def normalize_lfm3_messages(messages):
    if not isinstance(messages, list) or not 0 < len(messages) <= 4096:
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
        msg = dict(role=role, content=_normalize_lfm3_content(raw.get("content"), role))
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


def _assistant_signature(message):
    sig = base.assistant_signature(message)
    sig.pop("reasoning", None)
    sig.pop("thinking", None)
    return sig


def extract_images(
    messages,
    fingerprint_fn=_image_fingerprint,
    *,
    allow_local=True,
    allow_remote=True,
):
    """Extract ordered multimodal image descriptors from normalized messages."""
    images = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if _is_image_part(part):
                spec = part["image_url"]
                url = spec["url"]
                detail = spec.get("detail", "auto")
                _check_image_policy(url, allow_local=allow_local, allow_remote=allow_remote)
                if fingerprint_fn is _image_fingerprint:
                    fp = _image_fingerprint(url, allow_local=allow_local, allow_remote=allow_remote)
                else:
                    fp = fingerprint_fn(url)
                images.append(
                    dict(
                        url=url,
                        detail=detail,
                        fingerprint=fp,
                    )
                )
    return images


def expand_image_tokens(tokens, counts, token_id=DEFAULT_IMAGE_TOKEN_ID):
    placeholders = sum(1 for t in tokens if t == token_id)
    if placeholders != len(counts):
        raise AdapterError("native image token count mismatch", 502)
    out = []
    img_idx = 0
    for t in tokens:
        if t == token_id:
            out.extend([token_id] * counts[img_idx])
            img_idx += 1
        else:
            out.append(t)
    return out


# ---- Request validation & CLI helpers ----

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


def extract_thinking_options(payload, default_enable_thinking=False):
    extra = payload.get("extra_body") if isinstance(payload.get("extra_body"), dict) else {}
    ctk = payload.get("chat_template_kwargs")
    if ctk is None:
        ctk = extra.get("chat_template_kwargs")
    if ctk is not None and not isinstance(ctk, dict):
        raise AdapterError("chat_template_kwargs must be an object")
    ctk = ctk or {}

    enable_thinking = None
    for src, key in (
        (ctk, "enable_thinking"),
        (payload, "enable_thinking"),
        (extra, "enable_thinking"),
    ):
        if key in src and src[key] is not None:
            if type(src[key]) is not bool:
                raise AdapterError("enable_thinking must be a boolean")
            enable_thinking = src[key]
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
        effort_label = key
    else:
        if enable_thinking is None:
            enable_thinking = bool(default_enable_thinking)
        effort_label = "on" if enable_thinking else "off"

    preserve_thinking = False
    for src in (ctk, payload, extra):
        if "preserve_thinking" in src and src["preserve_thinking"] is not None:
            if type(src["preserve_thinking"]) is not bool:
                raise AdapterError("preserve_thinking must be a boolean")
            preserve_thinking = src["preserve_thinking"]
            break

    return enable_thinking, preserve_thinking, effort_label


DEFAULT_DRY_BREAKERS = ("\n", ":", '"', "*")
CLS_SALIENCE_MODES = ("intrinsic", "hybrid", "plugins")
CLS_QUERY_FIELDS = ("cls_session", "cls_repo", "cls_strict", "cls_query_symbols")
CLS_ENDPOINTS = ("/v1/cls/ingest", "/v1/cls/load", "/v1/cls/diff", "/v1/cls/rollback")


class ClsEscalatedError(AdapterError):
    """Raised when `cls_strict=True` escalates a CLS query to O(L) (`route == 'escalate_ol'`)."""

    def __init__(self, routed, message=None):
        self.routed = dict(routed) if isinstance(routed, dict) else {}
        if message is None:
            reason = self.routed.get("spill_reason", "spill_escalated")
            session = self.routed.get("cls_session", "")
            message = f"cls_spill_escalated: session {session!r} requires O(L) escalation ({reason})"
        super().__init__(message, status=409)


def _require_non_empty_str(value, field_name):
    if type(value) is not str or not value.strip():
        raise AdapterError(f"{field_name} must be a non-empty string", 400)
    return value


def _encode_utf8_str(value, field_name):
    if type(value) is not str:
        raise AdapterError(f"{field_name} must be a UTF-8 string", 400)
    try:
        return value.encode("utf-8")
    except UnicodeEncodeError:
        raise AdapterError(f"{field_name} must be valid UTF-8", 400)


def _reject_unknown_fields(payload, allowed, endpoint_name):
    if not isinstance(payload, dict):
        raise AdapterError("request payload must be a JSON object", 400)
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise AdapterError(
            f"{endpoint_name}: unknown field(s): {', '.join(unknown)}", 400
        )


def _is_cls_strict_escalation(payload, routed):
    if not isinstance(routed, dict):
        return False
    return routed.get("route") == "escalate_ol" or (
        bool(payload.get("cls_strict")) and bool(routed.get("escalated"))
    )


def validate_cls_ingest(payload):
    allowed = {
        "session",
        "repo",
        "context_file",
        "context",
        "save_path",
        "hippo_tokens",
        "salience",
        "tokenizer_path",
    }
    _reject_unknown_fields(payload, allowed, "/v1/cls/ingest")
    if "session" not in payload:
        raise AdapterError("session is required", 400)
    session = _require_non_empty_str(payload["session"], "session")
    repo = _require_non_empty_str(payload["repo"], "repo") if "repo" in payload else session

    has_file = "context_file" in payload
    has_inline = "context" in payload
    if has_file == has_inline:
        raise AdapterError(
            "exactly one of context_file or context must be provided", 400
        )
    context_file = _require_non_empty_str(payload["context_file"], "context_file") if has_file else None
    inline_bytes = _encode_utf8_str(payload["context"], "context") if has_inline else None

    save_path = _require_non_empty_str(payload["save_path"], "save_path") if "save_path" in payload else None
    hippo_tokens = None
    if "hippo_tokens" in payload:
        ht = payload["hippo_tokens"]
        if type(ht) is not int or not (0 < ht <= 0xFFFFFFFF):
            raise AdapterError("hippo_tokens must be a positive integer", 400)
        hippo_tokens = ht
    salience = None
    if "salience" in payload:
        sal = payload["salience"]
        if type(sal) is not str or sal not in CLS_SALIENCE_MODES:
            raise AdapterError(
                f"salience must be one of: {', '.join(CLS_SALIENCE_MODES)}", 400
            )
        salience = sal
    tokenizer_path = (
        _require_non_empty_str(payload["tokenizer_path"], "tokenizer_path")
        if "tokenizer_path" in payload
        else None
    )
    return dict(
        session=session,
        repo=repo,
        context_file=context_file,
        inline_bytes=inline_bytes,
        save_path=save_path,
        hippo_tokens=hippo_tokens,
        salience=salience,
        tokenizer_path=tokenizer_path,
    )


def validate_cls_load(payload):
    allowed = {"session", "load_path", "repo"}
    _reject_unknown_fields(payload, allowed, "/v1/cls/load")
    if "session" not in payload:
        raise AdapterError("session is required", 400)
    if "load_path" not in payload:
        raise AdapterError("load_path is required", 400)
    session = _require_non_empty_str(payload["session"], "session")
    load_path = _require_non_empty_str(payload["load_path"], "load_path")
    repo = _require_non_empty_str(payload["repo"], "repo") if "repo" in payload else None
    return dict(session=session, load_path=load_path, repo=repo)


def validate_cls_diff(payload):
    allowed = {"session", "repo", "diff_file", "diff", "save_path", "tokenizer_path"}
    _reject_unknown_fields(payload, allowed, "/v1/cls/diff")
    if "session" not in payload:
        raise AdapterError("session is required", 400)
    session = _require_non_empty_str(payload["session"], "session")
    repo = _require_non_empty_str(payload["repo"], "repo") if "repo" in payload else session

    has_file = "diff_file" in payload
    has_inline = "diff" in payload
    if has_file == has_inline:
        raise AdapterError("exactly one of diff_file or diff must be provided", 400)
    diff_file = _require_non_empty_str(payload["diff_file"], "diff_file") if has_file else None
    inline_bytes = _encode_utf8_str(payload["diff"], "diff") if has_inline else None

    save_path = _require_non_empty_str(payload["save_path"], "save_path") if "save_path" in payload else None
    tokenizer_path = (
        _require_non_empty_str(payload["tokenizer_path"], "tokenizer_path")
        if "tokenizer_path" in payload
        else None
    )
    return dict(
        session=session,
        repo=repo,
        diff_file=diff_file,
        inline_bytes=inline_bytes,
        save_path=save_path,
        tokenizer_path=tokenizer_path,
    )


def validate_cls_rollback(payload):
    _reject_unknown_fields(payload, set(), "/v1/cls/rollback")
    return {}


def extract_cls_options(payload):
    """Extract and validate optional per-request CLS query options (top-level or `extra_body`)."""
    if not isinstance(payload, dict):
        raise AdapterError("request payload must be a JSON object", 400)
    extra = payload.get("extra_body") if isinstance(payload.get("extra_body"), dict) else {}

    def get_raw(name):
        if name in payload:
            return True, payload[name]
        if name in extra:
            return True, extra[name]
        return False, None

    has_session, raw_session = get_raw("cls_session")
    has_repo, raw_repo = get_raw("cls_repo")
    has_strict, raw_strict = get_raw("cls_strict")
    has_syms, raw_syms = get_raw("cls_query_symbols")

    if not has_session:
        if has_repo or has_strict or has_syms:
            raise AdapterError(
                "cls_repo, cls_strict, and cls_query_symbols require cls_session", 400
            )
        return None

    session = _require_non_empty_str(raw_session, "cls_session")
    repo = _require_non_empty_str(raw_repo, "cls_repo") if has_repo else session

    if has_strict:
        if type(raw_strict) is not bool:
            raise AdapterError("cls_strict must be a boolean", 400)
        strict = raw_strict
    else:
        strict = True

    if has_syms:
        if type(raw_syms) is not list:
            raise AdapterError("cls_query_symbols must be a list of non-empty strings", 400)
        if any(type(item) is not str or not item.strip() for item in raw_syms):
            raise AdapterError(
                "cls_query_symbols entries must be non-empty strings", 400
            )
        query_symbols = list(raw_syms)
    else:
        query_symbols = []

    return dict(
        session=session,
        repo=repo,
        strict=strict,
        query_symbols=query_symbols,
    )


def resolve_dry_breakers(tokenizer, breakers=None, vocab_size=None):
    """Encode single-token DRY sequence breaker strings into sorted deduplicated token IDs."""
    items = DEFAULT_DRY_BREAKERS if breakers is None else breakers
    ids = set()
    for s in items:
        tids = tokenizer.encode(s, add_special_tokens=False)
        if (
            len(tids) == 1
            and type(tids[0]) is int
            and tids[0] >= 0
            and (vocab_size is None or tids[0] < vocab_size)
        ):
            ids.add(tids[0])
    return sorted(ids)


def detect_tail_cycle(tokens, min_repeats):
    """Return repeating tail period in 1..64 if last `min_repeats * period` tokens repeat identically."""
    if type(min_repeats) is not int or min_repeats < 2:
        return None
    n = len(tokens)
    max_period = min(64, n // min_repeats)
    for period in range(1, max_period + 1):
        tail = tokens[n - period :]
        matched = True
        for rep in range(2, min_repeats + 1):
            start = n - rep * period
            if tokens[start : start + period] != tail:
                matched = False
                break
        if matched:
            return period
    return None


def validate_lfm3_options(payload, maximum, accepted_models, default_enable_thinking=False):
    if not isinstance(payload, dict):
        raise AdapterError("request payload must be a JSON object")
    accepted_lower = {m.lower() for m in accepted_models}
    default_model = accepted_models[0]
    model = payload.get("model", default_model)
    if not isinstance(model, str) or model.strip().lower() not in accepted_lower:
        raise AdapterError(f"unknown model; use one of: {', '.join(accepted_models)}")

    enable_thinking, preserve_thinking, effort_label = extract_thinking_options(
        payload, default_enable_thinking=default_enable_thinking
    )
    sampling = q4.extract_sampling_options(payload)
    stop_seqs = q4.extract_stop_sequences(payload)
    extract_cls_options(payload)

    extra = payload.get("extra_body") if isinstance(payload.get("extra_body"), dict) else {}
    max_image_tokens = payload.get("max_image_tokens", extra.get("max_image_tokens"))
    if max_image_tokens is not None:
        if type(max_image_tokens) is not int or not (1 <= max_image_tokens <= 4096):
            raise AdapterError("max_image_tokens must be an integer in 1..4096")

    forwarded = dict(payload)
    forwarded["model"] = base.MODEL_ID
    forwarded["temperature"] = 0
    forwarded["top_p"] = 1
    forwarded["presence_penalty"] = 0
    forwarded["frequency_penalty"] = 0
    for k in (
        "stop",
        "reasoning_effort",
        "enable_thinking",
        "preserve_thinking",
        "chat_template_kwargs",
        "top_k",
        "min_p",
        "repetition_penalty",
        "seed",
        "extra_body",
        "max_image_tokens",
    ) + q4.THINKING_BUDGET_FIELDS + q4.DRY_FIELDS + CLS_QUERY_FIELDS:
        forwarded.pop(k, None)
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
        cleaned = []
        for msg in forwarded["messages"]:
            if isinstance(msg, dict):
                mcopy = dict(msg)
                for rk in ("reasoning_content", "reasoning", "thinking"):
                    if rk in mcopy and mcopy[rk] is None:
                        mcopy.pop(rk, None)
                if isinstance(mcopy.get("tool_calls"), list):
                    norm_calls = []
                    for tc in mcopy["tool_calls"]:
                        if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                            fn = tc["function"]
                            args_val = fn.get("arguments")
                            if isinstance(args_val, str) and args_val.strip() in ("", "null"):
                                fn_copy = dict(fn)
                                fn_copy["arguments"] = "{}"
                                tc_copy = dict(tc)
                                tc_copy["function"] = fn_copy
                                norm_calls.append(tc_copy)
                                continue
                        norm_calls.append(tc)
                    mcopy["tool_calls"] = norm_calls
                cleaned.append(mcopy)
            else:
                cleaned.append(msg)
        forwarded["messages"] = cleaned

    req_budget = forwarded.get("max_completion_tokens", forwarded.get("max_tokens"))
    effective_cap = (
        maximum
        if type(req_budget) is not int or req_budget <= 0
        else max(maximum, req_budget)
    )
    _, tools, budget = base.validate_options(forwarded, effective_cap, allow_images=True)
    messages = normalize_lfm3_messages(forwarded.get("messages"))
    return (
        messages,
        tools,
        budget,
        enable_thinking,
        preserve_thinking,
        effort_label,
        sampling,
        stop_seqs,
        max_image_tokens,
        model,
    )


def format_sse_event(obj):
    return ("data: " + json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n\n").encode("utf-8")


def format_sse_done():
    return b"data: [DONE]\n\n"


def _default_warm_tokens(context):
    return min(q4.WARM_TOKENS, max(0, int(context) - 8))


def derive_model_aliases(checkpoint, model_id=None, has_vision=False):
    primary = model_id.strip() if model_id else (Path(checkpoint).name or "lfm3")
    family_aliases = VISION_MODEL_ALIASES if has_vision else TEXT_MODEL_ALIASES
    out = []
    seen = set()
    for name in (primary,) + family_aliases:
        low = name.lower()
        if low not in seen:
            seen.add(low)
            out.append(name)
    return tuple(out)


def checkpoint_meta(checkpoint):
    cfg = json.loads((Path(checkpoint) / "config.json").read_text(encoding="utf-8"))
    txt = cfg.get("text_config", cfg)
    max_ctx = txt.get("max_position_embeddings", 128000)
    vocab_size = txt.get("vocab_size", cfg.get("vocab_size", 128000))
    raw_eos = cfg.get("eos_token_id", txt.get("eos_token_id", DEFAULT_EOS_TOKEN_ID))
    eos = raw_eos if isinstance(raw_eos, list) else [raw_eos]
    vc = cfg.get("vision_config")
    has_vision = isinstance(vc, dict) and vc.get("model_type") == "lfm3_vl_vision"
    image_token_id = cfg.get("image_token_id", DEFAULT_IMAGE_TOKEN_ID)
    return dict(
        max_ctx=max_ctx,
        vocab_size=vocab_size,
        eos=eos,
        has_vision=has_vision,
        image_token_id=image_token_id,
    )


def native_command(
    binary,
    checkpoint,
    context,
    *,
    knobs=DEFAULT_KNOBS,
    draft=None,
    tree_nodes=DEFAULT_TREE_NODES,
):
    cmd = [
        str(binary),
        "session",
        str(checkpoint),
        "--context",
        str(context),
        "--knobs",
        str(knobs),
    ]
    if draft is not None:
        if type(tree_nodes) is not int or not (1 <= tree_nodes <= 31):
            raise ValueError("tree_nodes must be an integer in 1..31")
        cmd += ["--draft", str(draft), "--tree", "--tree-nodes", str(tree_nodes)]
    return cmd


# ---- Backend & HTTP Server ----


class ClsStreamingNativeSession(q4.StreamingNativeSession):
    """StreamingNativeSession handling `nano session` CLS `routed` events and strict escalation."""

    def __init__(self, command, timeout=900, **kwargs):
        super().__init__(command, timeout=timeout, **kwargs)
        self.last_cls_routed = None

    def _exchange_cls(self, payload, on_delta=None, on_cls_routed=None):
        if self.process is None or self.process.poll() is not None:
            raise ProtocolError("native session is not running")
        self.last_cls_routed = None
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
                    if (
                        isinstance(obj, dict)
                        and obj.get("cls_event") == "routed"
                        and "tokens" not in obj
                    ):
                        self.last_cls_routed = obj
                        if on_cls_routed is not None:
                            on_cls_routed(obj)
                        if _is_cls_strict_escalation(payload, obj):
                            result.put((True, obj))
                            return
                        continue
                    if isinstance(obj, dict) and "delta" in obj and "tokens" not in obj:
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

    def request(self, payload, on_cls_routed=None):
        if payload.get("cls_cmd") == "query" or on_cls_routed is not None:
            return self._exchange_cls(payload, on_delta=None, on_cls_routed=on_cls_routed)
        self.last_cls_routed = None
        return super().request(payload)

    def request_stream(self, payload, on_delta=None, on_cls_routed=None):
        return self._exchange_cls(payload, on_delta=on_delta, on_cls_routed=on_cls_routed)


class LFM3Backend(q4.Qwen4Backend):
    allow_images = True

    def __init__(
        self,
        tokenizer,
        command,
        context,
        eos,
        vocab_size,
        maximum=4096,
        timeout=900,
        worker_factory=ClsStreamingNativeSession,
        model_id="lfm3",
        model_aliases=None,
        default_enable_thinking=False,
        has_vision=False,
        image_token_id=DEFAULT_IMAGE_TOKEN_ID,
        max_image_tokens=DEFAULT_MAX_IMAGE_TOKENS,
        warm_tokens=q4.WARM_TOKENS,
        max_queue=q4.MAX_QUEUE,
        fingerprint_fn=_image_fingerprint,
        allow_local_images=True,
        allow_remote_images=True,
    ):
        super().__init__(
            tokenizer,
            command,
            context,
            eos,
            vocab_size,
            maximum=maximum,
            timeout=timeout,
            worker_factory=worker_factory,
            reasoning_effort="low" if default_enable_thinking else "off",
            warm_tokens=warm_tokens,
            cartridge_cache=None,
            max_queue=max_queue,
        )
        self.model_id = model_id
        self.has_vision = bool(has_vision)
        self.model_aliases = (
            tuple(model_aliases)
            if model_aliases
            else derive_model_aliases(model_id, model_id, has_vision=self.has_vision)
        )
        self.default_enable_thinking = bool(default_enable_thinking)
        self.image_token_id = int(image_token_id)
        self.max_image_tokens = int(max_image_tokens)
        self.allow_local_images = bool(allow_local_images)
        self.allow_remote_images = bool(allow_remote_images)
        self.draft_enabled = "--draft" in command
        self.tree_nodes = None
        if "--tree-nodes" in command:
            idx = command.index("--tree-nodes")
            if idx + 1 < len(command):
                self.tree_nodes = int(command[idx + 1])
        self._fingerprint_fn = fingerprint_fn
        # List of (expanded_start_pos, token_count, byte_sha256, max_image_tokens)
        self.cached_images = []
        self.cls_hippo_tokens = {}

    def _invalidate_prefix_cache(self):
        self.cached_ids = []
        self.cached_images = []
        self.needs_reset = True

    def ensure_worker(self):
        if self.closed:
            raise AdapterError("adapter is closed", 503)
        if self.worker is None:
            self.worker = self.worker_factory(self.command, timeout=self.timeout).__enter__()
            self.worker_starts += 1
            self._warm()
        return self.worker

    def cls_ingest(self, payload):
        if self.closed:
            raise AdapterError("adapter is closed", 503)
        parsed = validate_cls_ingest(payload)
        tmp_path = None
        try:
            if parsed["inline_bytes"] is not None:
                with tempfile.NamedTemporaryFile(
                    mode="wb", prefix="lfm3-cls-ctx-", suffix=".txt", delete=False
                ) as tf:
                    tmp_path = tf.name
                    tf.write(parsed["inline_bytes"])
                ctx_path = tmp_path
            else:
                ctx_path = parsed["context_file"]
            self.active = True
            try:
                worker = self.ensure_worker()
                self.sequence += 1
                req = dict(
                    id=self.sequence,
                    cls_cmd="ingest",
                    cls_session=parsed["session"],
                    cls_repo=parsed["repo"],
                    cls_context_file=ctx_path,
                )
                if parsed["save_path"] is not None:
                    req["cls_save_path"] = parsed["save_path"]
                if parsed["hippo_tokens"] is not None:
                    req["cls_hippo_tokens"] = parsed["hippo_tokens"]
                if parsed["salience"] is not None:
                    req["cls_salience"] = parsed["salience"]
                if parsed["tokenizer_path"] is not None:
                    req["cls_tokenizer_path"] = parsed["tokenizer_path"]
                self._invalidate_prefix_cache()
                resp = worker.request(req)
                self._invalidate_prefix_cache()
                if (
                    not isinstance(resp, dict)
                    or resp.get("id") != req["id"]
                    or resp.get("cls_event") != "ingested"
                ):
                    raise AdapterError("invalid native CLS ingest response", 502)
                if type(resp.get("hippo_tokens")) is int and resp["hippo_tokens"] >= 0:
                    self.cls_hippo_tokens[parsed["session"]] = resp["hippo_tokens"]
                return resp
            except BaseException:
                self.failures += 1
                self.abort()
                raise
            finally:
                self.active = False
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def cls_load(self, payload):
        if self.closed:
            raise AdapterError("adapter is closed", 503)
        parsed = validate_cls_load(payload)
        self.active = True
        try:
            worker = self.ensure_worker()
            self.sequence += 1
            req = dict(
                id=self.sequence,
                cls_cmd="load",
                cls_session=parsed["session"],
                cls_load_path=parsed["load_path"],
            )
            if parsed["repo"] is not None:
                req["cls_repo"] = parsed["repo"]
            resp = worker.request(req)
            if (
                not isinstance(resp, dict)
                or resp.get("id") != req["id"]
                or resp.get("cls_event") != "loaded"
            ):
                raise AdapterError("invalid native CLS load response", 502)
            if type(resp.get("hippo_tokens")) is int and resp["hippo_tokens"] >= 0:
                self.cls_hippo_tokens[parsed["session"]] = resp["hippo_tokens"]
            return resp
        except BaseException:
            self.failures += 1
            self.abort()
            raise
        finally:
            self.active = False

    def cls_diff(self, payload):
        if self.closed:
            raise AdapterError("adapter is closed", 503)
        parsed = validate_cls_diff(payload)
        tmp_path = None
        try:
            if parsed["inline_bytes"] is not None:
                with tempfile.NamedTemporaryFile(
                    mode="wb", prefix="lfm3-cls-diff-", suffix=".diff", delete=False
                ) as tf:
                    tmp_path = tf.name
                    tf.write(parsed["inline_bytes"])
                diff_path = tmp_path
            else:
                diff_path = parsed["diff_file"]
            self.active = True
            try:
                worker = self.ensure_worker()
                self.sequence += 1
                req = dict(
                    id=self.sequence,
                    cls_cmd="diff",
                    cls_session=parsed["session"],
                    cls_repo=parsed["repo"],
                    cls_diff_file=diff_path,
                )
                if parsed["save_path"] is not None:
                    req["cls_save_path"] = parsed["save_path"]
                if parsed["tokenizer_path"] is not None:
                    req["cls_tokenizer_path"] = parsed["tokenizer_path"]
                self._invalidate_prefix_cache()
                resp = worker.request(req)
                self._invalidate_prefix_cache()
                if (
                    not isinstance(resp, dict)
                    or resp.get("id") != req["id"]
                    or resp.get("cls_event") != "diff_applied"
                ):
                    raise AdapterError("invalid native CLS diff response", 502)
                if type(resp.get("hippo_tokens")) is int and resp["hippo_tokens"] >= 0:
                    self.cls_hippo_tokens[parsed["session"]] = resp["hippo_tokens"]
                return resp
            except BaseException:
                self.failures += 1
                self.abort()
                raise
            finally:
                self.active = False
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def cls_rollback(self, payload):
        if self.closed:
            raise AdapterError("adapter is closed", 503)
        validate_cls_rollback(payload)
        self.active = True
        try:
            worker = self.ensure_worker()
            self.sequence += 1
            req = dict(id=self.sequence, cls_cmd="rollback")
            self._invalidate_prefix_cache()
            resp = worker.request(req)
            self._invalidate_prefix_cache()
            if (
                not isinstance(resp, dict)
                or resp.get("id") != req["id"]
                or resp.get("cls_event") != "rolled_back"
            ):
                raise AdapterError("invalid native CLS rollback response", 502)
            return resp
        except BaseException:
            self.failures += 1
            self.abort()
            raise
        finally:
            self.active = False

    def abort(self):
        self.cached_images = []
        self.cls_hippo_tokens = {}
        super().abort()

    def close(self):
        self.cached_images = []
        self.cls_hippo_tokens = {}
        super().close()

    def prepare(self, payload):
        if self.closed:
            raise AdapterError("adapter is closed", 503)
        (
            messages,
            tools,
            budget,
            enable_thinking,
            preserve_thinking,
            effort_label,
            sampling,
            stop_seqs,
            req_mit_override,
            req_model,
        ) = validate_lfm3_options(
            payload,
            self.maximum,
            self.model_aliases,
            default_enable_thinking=self.default_enable_thinking,
        )
        cls_opts = extract_cls_options(payload)
        reordered = q4.reorder_tool_messages(messages)
        images = extract_images(
            reordered,
            fingerprint_fn=self._fingerprint_fn,
            allow_local=self.allow_local_images,
            allow_remote=self.allow_remote_images,
        )
        if cls_opts is not None and images:
            raise AdapterError("CLS queries do not support image inputs", 400)
        if images and not self.has_vision:
            raise AdapterError("loaded checkpoint does not support vision inputs", 400)
        base_mit = req_mit_override if req_mit_override is not None else self.max_image_tokens
        req_max_image_tokens = (
            min(base_mit, LOW_DETAIL_MAX_IMAGE_TOKENS)
            if images and all(img["detail"] == "low" for img in images)
            else base_mit
        )

        rendered = copy.deepcopy(reordered)
        splices = {}
        if cls_opts is None:
            for rec in self.records:
                index = rec["index"]
                if index >= len(reordered) or base.fingerprint(reordered[:index]) != rec["prefix"]:
                    continue
                current = reordered[index]
                if _assistant_signature(current) != rec["signature"]:
                    continue
                if "reasoning_content" in current and current["reasoning_content"] != rec.get("reasoning", ""):
                    continue
                # Preserve exact native generated token IDs when prior turn is echoed back.
                rendered[index] = dict(role="assistant", content=SENTINEL.format(index))
                tok_ids = rec.get("token_ids")
                if tok_ids is None:
                    tok_ids = list(self.tokenizer.encode(rec["raw"], add_special_tokens=False))
                splices[index] = (tok_ids, rec.get("thinking_prefilled", False), rec.get("close_suffix", ""))

        text = render_lfm3_prompt(
            rendered,
            tools=tools,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            preserve_thinking=preserve_thinking,
        )
        located = []
        for index, (tok_ids, thinking_prefilled, close_suffix) in splices.items():
            wrapper = WRAPPER.format(SENTINEL.format(index))
            if text.count(wrapper) != 1:
                raise AdapterError("recorded model turn did not render as expected", 500)
            located.append((text.index(wrapper), wrapper, tok_ids, thinking_prefilled, close_suffix))
        located.sort(key=lambda item: item[0])

        raw_ids = []
        cursor = 0
        for pos, wrapper, tok_ids, thinking_prefilled, close_suffix in located:
            open_prefix = f"{IM_START}assistant\n{THINK_OPEN}" if thinking_prefilled else f"{IM_START}assistant\n{THINK_OPEN}{THINK_CLOSE}"
            raw_ids.extend(self.tokenizer.encode(text[cursor:pos] + open_prefix, add_special_tokens=False))
            raw_ids.extend(tok_ids)
            if close_suffix:
                raw_ids.extend(self.tokenizer.encode(close_suffix, add_special_tokens=False))
            cursor = pos + len(wrapper) - 1
        if cursor < len(text):
            raw_ids.extend(self.tokenizer.encode(text[cursor:], add_special_tokens=False))

        if not raw_ids or any(type(t) is not int or not 0 <= t < self.vocab_size for t in raw_ids):
            raise AdapterError("invalid template token IDs", 500)

        if self.has_vision:
            placeholder_count = sum(1 for t in raw_ids if t == self.image_token_id)
            if placeholder_count != len(images):
                raise AdapterError("image placeholder count does not match image inputs", 400)

        if cls_opts is not None:
            hit = False
            reused = 0
            ids = raw_ids
            suffix = raw_ids
            suffix_images = []
            prefix_images = []
        else:
            # Expand leading images that match the live session's committed cache so
            # multi-turn follow-ups reuse image KV without re-encoding.
            expanded_ids = []
            matched_images = 0
            prefix_ok = not self.needs_reset
            img_cursor = 0
            for tok in raw_ids:
                if self.has_vision and tok == self.image_token_id:
                    img = images[img_cursor]
                    if prefix_ok and img_cursor < len(self.cached_images):
                        c_start, c_count, c_fp, c_max = self.cached_images[img_cursor]
                        if (
                            c_start == len(expanded_ids)
                            and c_fp == img["fingerprint"]
                            and c_max == req_max_image_tokens
                        ):
                            expanded_ids.extend([self.image_token_id] * c_count)
                            matched_images += 1
                        else:
                            prefix_ok = False
                            expanded_ids.append(tok)
                    else:
                        expanded_ids.append(tok)
                    img_cursor += 1
                else:
                    expanded_ids.append(tok)

            hit = (
                prefix_ok
                and matched_images == len(self.cached_images)
                and len(expanded_ids) >= len(self.cached_ids)
                and expanded_ids[: len(self.cached_ids)] == self.cached_ids
            )
            if hit:
                reused = len(self.cached_ids)
                ids = expanded_ids
                suffix = ids[reused:]
                suffix_images = images[matched_images:]
                prefix_images = list(self.cached_images)
            else:
                reused = 0
                ids = raw_ids
                suffix = raw_ids
                suffix_images = images
                prefix_images = []

        hippo_est = self.cls_hippo_tokens.get(cls_opts["session"], 0) if cls_opts is not None else 0
        remaining = self.context - hippo_est - len(ids)
        if remaining <= 0:
            raise AdapterError(
                f"This model's maximum context length is {self.context} tokens. "
                f"However, your messages (plus {hippo_est} CLS hippocampus tokens) resulted in "
                f"{hippo_est + len(ids)} tokens (context_length_exceeded).",
                400,
            )
        split_tail_for_image_budget = False
        if suffix_images:
            headroom = remaining - len(suffix_images) * (req_max_image_tokens - 1)
            if headroom < budget:
                # Defer exact budget clamping until after the image chunk returns image_token_counts.
                split_tail_for_image_budget = True
            if budget > remaining:
                budget = remaining
        elif budget > remaining:
            budget = remaining
        if not suffix:
            raise AdapterError("request has no new template suffix")

        # Keep Qwen4Backend.execute_stream emitting the caller's/configured LFM3 model ID.
        plan_payload = dict(payload)
        plan_payload["model"] = req_model

        return dict(
            payload=plan_payload,
            messages=messages,
            reordered_messages=reordered,
            tools=tools,
            budget=budget,
            ids=ids,
            suffix=suffix,
            reused=reused,
            reset=False if cls_opts is not None else (not hit),
            epoch=self.epoch,
            effort=effort_label,
            thinking_prefilled=enable_thinking,
            preserve_thinking=preserve_thinking,
            sampling=sampling,
            stop=stop_seqs,
            cache_source="cls" if cls_opts is not None else ("gpu" if hit else "cold"),
            suffix_images=suffix_images,
            prefix_images=prefix_images,
            max_image_tokens=req_max_image_tokens,
            split_tail_for_image_budget=split_tail_for_image_budget,
            cls=cls_opts,
        )

    def _run_native_chunks(self, plan, on_delta=None, on_cls_routed=None):
        prefill_seconds = 0.0
        decode_seconds = 0.0
        before = plan["reused"]
        suffix = plan["suffix"]
        suffix_images = plan["suffix_images"]
        cls_opts = plan.get("cls")
        actual_ids = list(plan["ids"][:before])
        actual_images = list(plan["prefix_images"])
        img_cursor = 0
        response = None
        generated = []
        smp = plan.get("sampling") or {}
        lbr = smp.get("loop_breaker_repeats", 0)
        cycle_threshold = max(6, lbr + 2) if lbr >= 3 else 0
        can_stream = (on_delta is not None or cycle_threshold > 0) and hasattr(
            self.worker, "request_stream"
        )
        streamed_ids = []
        cycle_broken = [False]

        def cycle_on_delta(tok, is_eos):
            if plan.get("cancelled") or plan["epoch"] != self.epoch or self.closed:
                return
            if cycle_broken[0]:
                return
            if not is_eos and type(tok) is int:
                streamed_ids.append(tok)
                period = detect_tail_cycle(streamed_ids, cycle_threshold)
                if period is not None:
                    cycle_broken[0] = True
                    plan["cycle_broken"] = True
                    plan["cycle_period"] = period
                    self.needs_reset = True
                    if hasattr(self.worker, "cancel"):
                        self.worker.cancel()
                    return
            if on_delta is not None:
                on_delta(tok, is_eos)

        stream_cb = cycle_on_delta if cycle_threshold > 0 else on_delta

        if cls_opts is not None:
            # CLS queries must send all query tokens in a single `cls_cmd: "query"` frame.
            chunks = [suffix]
            split_tail = False
        else:
            chunks = [
                suffix[start : start + base.NATIVE_CHUNK]
                for start in range(0, len(suffix), base.NATIVE_CHUNK)
            ]
            split_tail = bool(plan.get("split_tail_for_image_budget")) and self.has_vision and bool(suffix_images)
            if split_tail and chunks:
                last_chunk = chunks[-1]
                last_img_pos = -1
                for i, tok in enumerate(last_chunk):
                    if tok == self.image_token_id:
                        last_img_pos = i
                if 0 <= last_img_pos < len(last_chunk) - 1:
                    chunks[-1:] = [
                        last_chunk[: last_img_pos + 1],
                        last_chunk[last_img_pos + 1 :],
                    ]

        for idx, chunk in enumerate(chunks):
            if plan["epoch"] != self.epoch or self.closed:
                raise AdapterError("request cancelled", 499)
            if plan.get("cancelled"):
                break
            final = idx == len(chunks) - 1
            n_chunk_imgs = sum(1 for t in chunk if t == self.image_token_id) if self.has_vision else 0
            chunk_images = suffix_images[img_cursor : img_cursor + n_chunk_imgs]
            img_cursor += n_chunk_imgs
            if final and split_tail and not chunk_images:
                total_prompt = len(actual_ids) + len(chunk)
                remaining = self.context - total_prompt
                if remaining <= 0:
                    raise AdapterError(
                        f"This model's maximum context length is {self.context} tokens. "
                        f"However, your messages resulted in {total_prompt} tokens (context_length_exceeded).",
                        400,
                    )
                if plan["budget"] > remaining:
                    plan["budget"] = remaining
            self.sequence += 1
            req = dict(
                id=self.sequence,
                tokens=chunk,
                max_tokens=plan["budget"] if final else 0,
                reset=False if cls_opts is not None else (plan["reset"] and idx == 0),
                return_logits=False,
            )
            if cls_opts is not None:
                req["cls_cmd"] = "query"
                req["cls_session"] = cls_opts["session"]
                req["cls_repo"] = cls_opts["repo"]
                req["cls_strict"] = cls_opts["strict"]
                if cls_opts["query_symbols"]:
                    req["cls_query_symbols"] = list(cls_opts["query_symbols"])
            if chunk_images:
                req["images"] = [img["url"] for img in chunk_images]
                req["max_image_tokens"] = plan["max_image_tokens"]
            if final and plan["budget"] > 0 and can_stream:
                req["stream"] = True
            if final and plan["budget"] > 0 and plan.get("sampling"):
                smp = plan["sampling"]
                for key, default in (
                    ("temperature", 0),
                    ("top_p", 1),
                    ("top_k", 0),
                    ("min_p", 0),
                    ("presence_penalty", 0),
                    ("frequency_penalty", 0),
                    ("repetition_penalty", 1),
                ):
                    if smp.get(key, default) != default:
                        req[key] = smp[key]
                if "seed" in smp:
                    req["seed"] = smp["seed"]
                dry_mult = smp.get("dry_multiplier", 0.0)
                if dry_mult > 0:
                    breakers = resolve_dry_breakers(
                        self.tokenizer,
                        smp.get("dry_sequence_breakers"),
                        vocab_size=self.vocab_size,
                    )
                    req["dry_multiplier"] = dry_mult
                    req["dry_base"] = smp.get("dry_base", 1.75)
                    req["dry_allowed_length"] = smp.get("dry_allowed_length", 2)
                    req["dry_penalty_last_n"] = smp.get("dry_penalty_last_n", 512)
                    req["dry_breakers"] = breakers
                    plan["dry_breakers"] = breakers
                if lbr >= 3:
                    req["loop_breaker_repeats"] = lbr
                mt = smp.get("max_thinking_tokens", 0)
                if mt and plan.get("thinking_prefilled"):
                    end_id = self.tokenizer.convert_tokens_to_ids(THINK_CLOSE)
                    if isinstance(end_id, int) and 0 < end_id < self.vocab_size:
                        req["max_thinking_tokens"] = mt
                        req["think_end_token"] = end_id

            routed_box = [None]

            def handle_cls_routed(ev):
                routed_box[0] = ev
                if on_cls_routed is not None:
                    on_cls_routed(ev)

            if cls_opts is not None:
                if req.get("stream"):
                    response = self.worker.request_stream(
                        req, on_delta=stream_cb, on_cls_routed=handle_cls_routed
                    )
                else:
                    response = self.worker.request(req, on_cls_routed=handle_cls_routed)
                routed = routed_box[0]
                if (
                    routed is None
                    and isinstance(response, dict)
                    and response.get("cls_event") == "routed"
                ):
                    routed = response
                if routed is None:
                    routed = getattr(self.worker, "last_cls_routed", None)
                if (
                    not isinstance(routed, dict)
                    or routed.get("cls_event") != "routed"
                    or routed.get("id") != req["id"]
                ):
                    raise AdapterError("invalid native CLS routed response", 502)
                plan["cls_routed"] = routed
                if _is_cls_strict_escalation(req, routed):
                    self._invalidate_prefix_cache()
                    raise ClsEscalatedError(routed)
                if response is routed or not isinstance(response, dict) or "tokens" not in response:
                    raise AdapterError("missing native response after CLS route", 502)
                hippo_pos = routed.get("hippo_pos")
                if type(hippo_pos) is not int or not (0 <= hippo_pos <= self.context):
                    raise AdapterError("invalid native CLS hippo_pos", 502)
                self.cls_hippo_tokens[cls_opts["session"]] = hippo_pos
                before = hippo_pos
            else:
                if req.get("stream"):
                    response = self.worker.request_stream(req, on_delta=stream_cb)
                else:
                    response = self.worker.request(req)

            if chunk_images:
                counts = response.get("image_token_counts") if isinstance(response, dict) else None
                if (
                    not isinstance(counts, list)
                    or len(counts) != len(chunk_images)
                    or any(type(c) is not int or c <= 0 for c in counts)
                ):
                    raise AdapterError("invalid native image token accounting", 502)
                expanded_chunk = expand_image_tokens(chunk, counts, token_id=self.image_token_id)
                pos = len(actual_ids)
                ci = 0
                for tok in chunk:
                    if tok == self.image_token_id:
                        cnt = counts[ci]
                        actual_images.append(
                            (pos, cnt, chunk_images[ci]["fingerprint"], plan["max_image_tokens"])
                        )
                        pos += cnt
                        ci += 1
                    else:
                        pos += 1
            else:
                expanded_chunk = chunk

            generated = self._check_native(
                response, req, before, expected_prefill=len(expanded_chunk)
            )
            actual_ids.extend(expanded_chunk)
            if cls_opts is not None or plan.get("cycle_broken"):
                plan.pop("committed_ids", None)
                self._invalidate_prefix_cache()
            else:
                committed = actual_ids + generated
                plan["committed_ids"] = committed
                self.cached_images = list(actual_images)
            before = response["cache_after"]
            prefill_seconds += response["prefill_seconds"]
            decode_seconds += response["decode_seconds"]

        if not plan.get("cancelled") and img_cursor != len(suffix_images):
            raise AdapterError("unconsumed image inputs in multimodal prefill", 502)
        plan["ids"] = actual_ids
        plan["suffix"] = actual_ids[plan["reused"] :]
        return response, generated, prefill_seconds, decode_seconds, 0.0

    def execute(self, plan):
        if plan.get("cls") is None:
            return super().execute(plan)
        self.active = True
        try:
            if plan["epoch"] != self.epoch or self.closed:
                raise AdapterError("request cancelled", 499)
            self.ensure_worker()
            on_delta = None
            if plan.get("stop") and hasattr(self.worker, "request_stream"):
                splitter = q4.IncrementalQwen4Splitter(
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
            self._invalidate_prefix_cache()
            if plan.get("cancelled"):
                print(
                    json.dumps(
                        dict(
                            event="request_cancelled",
                            generated_tokens=len(generated),
                            cache_after=0,
                            worker_alive=True,
                        )
                    ),
                    flush=True,
                )
                return None
            if plan["epoch"] != self.epoch or self.closed:
                raise AdapterError("request cancelled", 499)
            request_id = "chatcmpl-" + uuid.uuid4().hex
            result, _ = self._finalize_turn(
                plan, response, generated, prefill_seconds, decode_seconds, flush_seconds, request_id
            )
            return result
        except ClsEscalatedError:
            self._invalidate_prefix_cache()
            raise
        except BaseException:
            self.failures += 1
            self.abort()
            raise
        finally:
            self.active = False

    def execute_stream(self, plan, on_event):
        if plan.get("cls") is None:
            return super().execute_stream(plan, on_event)
        self.active = True
        try:
            if plan["epoch"] != self.epoch or self.closed:
                raise AdapterError("request cancelled", 499)
            self.ensure_worker()

            request_id = "chatcmpl-" + uuid.uuid4().hex
            created = int(time.time())
            model_name = plan["payload"].get("model", self.model_id)
            chunk_base = dict(
                id=request_id,
                object="chat.completion.chunk",
                created=created,
                model=model_name,
            )

            def emit_chunk(delta, finish=None):
                on_event(
                    (
                        "chunk",
                        dict(chunk_base, choices=[dict(index=0, delta=delta, finish_reason=finish)]),
                    )
                )

            role_emitted = [False]

            def ensure_role_emitted():
                if not role_emitted[0]:
                    role_emitted[0] = True
                    emit_chunk(dict(role="assistant"))

            def on_cls_routed(ev):
                if not _is_cls_strict_escalation(dict(cls_strict=plan["cls"]["strict"]), ev):
                    ensure_role_emitted()

            splitter = q4.IncrementalQwen4Splitter(
                self.tokenizer,
                plan["thinking_prefilled"],
                stop_sequences=plan.get("stop", ()),
                tools=plan["tools"],
                call_id_prefix=f"call_{request_id[9:]}_",
                allow_parallel_tool_calls=(plan["payload"].get("parallel_tool_calls") is not False),
            )
            stop_cancelled = [False]

            def on_delta(tok, is_eos):
                if plan.get("cancelled") or plan["epoch"] != self.epoch or self.closed:
                    return
                ensure_role_emitted()
                for field, value in splitter.feed_token(tok, is_eos):
                    emit_chunk({field: value})
                if splitter.stopped_by_sequence and not stop_cancelled[0]:
                    stop_cancelled[0] = True
                    if hasattr(self.worker, "cancel"):
                        self.worker.cancel()

            response, generated, prefill_seconds, decode_seconds, flush_seconds = self._run_native_chunks(
                plan, on_delta=on_delta, on_cls_routed=on_cls_routed
            )
            self._invalidate_prefix_cache()
            if plan.get("cancelled"):
                print(
                    json.dumps(
                        dict(
                            event="request_cancelled",
                            generated_tokens=len(generated),
                            cache_after=0,
                            worker_alive=True,
                        )
                    ),
                    flush=True,
                )
                return None
            if plan["epoch"] != self.epoch or self.closed:
                raise AdapterError("request cancelled", 499)

            result, parsed = self._finalize_turn(
                plan, response, generated, prefill_seconds, decode_seconds, flush_seconds, request_id
            )
            ensure_role_emitted()

            full_r = parsed["reasoning_content"]
            sent_r = splitter.already_reasoning()
            if full_r.startswith(sent_r) and len(full_r) > len(sent_r):
                emit_chunk({"reasoning_content": full_r[len(sent_r) :]})
            streamed_calls = splitter.streamed_tool_calls
            full_c = parsed["content"]
            sent_c = splitter.already_content()
            if (not streamed_calls or parsed["tool_calls"]) and full_c.startswith(sent_c) and len(full_c) > len(sent_c):
                emit_chunk({"content": full_c[len(sent_c) :]})

            streamed_n = len(streamed_calls)
            for index, call in enumerate(parsed["tool_calls"]):
                if index < streamed_n:
                    continue
                emit_chunk(dict(tool_calls=[dict(call, index=index)]))

            emit_chunk({}, finish=parsed["finish_reason"])
            if (plan["payload"].get("stream_options") or {}).get("include_usage", False):
                usage_chunk = dict(chunk_base, choices=[], usage=result["usage"])
                if "cls" in result:
                    usage_chunk["cls"] = result["cls"]
                on_event(("chunk", usage_chunk))
            on_event(("done", result))
            return result
        except ClsEscalatedError as error:
            self._invalidate_prefix_cache()
            on_event(("error", error))
            raise
        except BaseException as error:
            self.failures += 1
            self.abort()
            on_event(("error", error))
            raise
        finally:
            self.active = False

    def _finalize_turn(
        self, plan, response, generated, prefill_seconds, decode_seconds, flush_seconds, request_id
    ):
        cycle_was_broken = bool(plan.get("cycle_broken"))
        is_cls = plan.get("cls") is not None
        if cycle_was_broken or is_cls:
            self._invalidate_prefix_cache()
        else:
            self.cached_ids = plan["ids"] + generated
            self.needs_reset = False
        raw = self.tokenizer.decode(
            generated, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        visible_ids = generated[:-1] if generated and generated[-1] in self.eos else generated
        text = self.tokenizer.decode(
            visible_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        parsed = proto.parse_completion(
            text,
            plan["tools"],
            stopped=response["eos"],
            thinking_prefilled=plan["thinking_prefilled"],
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
        if cycle_was_broken:
            parsed["finish_reason"] = "stop"
        if (
            response["eos"]
            and not stopped_by_seq
            and not cycle_was_broken
            and plan["payload"].get("tool_choice") == "required"
            and not parsed["tool_calls"]
        ):
            raise AdapterError("model did not produce the required function call", 502)
        if plan["payload"].get("parallel_tool_calls") is False and len(parsed["tool_calls"]) > 1:
            raise AdapterError("model produced multiple calls when disabled", 502)
        for index, call in enumerate(parsed["tool_calls"]):
            call["id"] = f"call_{request_id[9:]}_{index}"
        message = dict(role="assistant", content=parsed["content"])
        if parsed["reasoning_content"]:
            message["reasoning_content"] = parsed["reasoning_content"]
        if parsed["tool_calls"]:
            message["tool_calls"] = parsed["tool_calls"]

        normalized = normalize_lfm3_messages([message, dict(role="user", content="")])[0]
        close_suffix = None
        if cycle_was_broken or is_cls:
            close_suffix = None
        elif response["eos"] and not stopped_by_seq and raw.endswith(IM_END):
            close_suffix = ""
        elif not response["eos"] and not stopped_by_seq and generated and not parsed["tool_calls"]:
            close_suffix = (
                (THINK_CLOSE + IM_END)
                if (plan["thinking_prefilled"] and THINK_CLOSE not in raw)
                else IM_END
            )
        if close_suffix is not None:
            self.records.append(
                dict(
                    index=len(plan["reordered_messages"]),
                    prefix=base.fingerprint(plan["reordered_messages"]),
                    signature=_assistant_signature(normalized),
                    raw=raw,
                    token_ids=list(generated),
                    close_suffix=close_suffix,
                    reasoning=parsed["reasoning_content"],
                    effort=plan["effort"],
                    thinking_prefilled=plan["thinking_prefilled"],
                )
            )
            self.records = self.records[-1024:]

        smp = plan.get("sampling") or {}
        smp_meta = dict(smp)
        if plan.get("dry_breakers") is not None:
            smp_meta["dry_breakers"] = list(plan["dry_breakers"])
        sampling_label = (
            "greedy"
            if (
                smp.get("temperature", 0) == 0
                and smp.get("presence_penalty", 0) == 0
                and smp.get("frequency_penalty", 0) == 0
                and smp.get("repetition_penalty", 1) == 1
                and smp.get("dry_multiplier", 0) == 0
                and smp.get("loop_breaker_repeats", 0) < 3
            )
            else "sampled"
        )
        nano_meta = dict(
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
            sampling_params=smp_meta,
            tree=self.draft_enabled,
            tree_nodes=self.tree_nodes,
        )
        if cycle_was_broken:
            nano_meta["cycle_broken"] = True
        model_name = plan["payload"].get("model", self.model_id)
        result = dict(
            id=request_id,
            object="chat.completion",
            created=int(time.time()),
            model=model_name,
            choices=[dict(index=0, message=message, finish_reason=parsed["finish_reason"])],
            usage=dict(
                prompt_tokens=len(plan["ids"]),
                completion_tokens=len(visible_ids),
                total_tokens=len(plan["ids"]) + len(visible_ids),
                prompt_tokens_details=dict(cached_tokens=plan["reused"]),
            ),
            nanoattention=nano_meta,
        )
        if plan.get("cls_routed") is not None:
            result["cls"] = dict(plan["cls_routed"])
        self.metrics.append(
            dict(
                result["nanoattention"],
                prompt_tokens=len(plan["ids"]),
                completion_tokens=len(visible_ids),
                finish_reason=parsed["finish_reason"],
                tool_call_count=len(parsed["tool_calls"]),
                worker_starts=self.worker_starts,
            )
        )
        self.metrics = self.metrics[-256:]
        return result, parsed


class LFM3Handler(q4.Qwen4Handler):
    def do_GET(self):
        backend = self.server.backend
        if self.path == "/health":
            self.json_response(
                200,
                dict(
                    status="listening",
                    model=backend.model_id,
                    context_length=backend.context,
                    vision=backend.has_vision,
                    draft=backend.draft_enabled,
                    tree_nodes=backend.tree_nodes,
                    cls=True,
                ),
            )
            return
        if self.path == "/v1/models":
            if not self.authenticated():
                self.json_response(401, dict(error=dict(message="unauthorized")))
                return
            self.json_response(
                200,
                dict(
                    object="list",
                    data=[
                        dict(
                            id=alias,
                            object="model",
                            owned_by="nanoattention",
                            context_length=backend.context,
                        )
                        for alias in backend.model_aliases
                    ],
                ),
            )
            return
        Handler.do_GET(self)

    def _read_json_body(self):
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

            return json.loads(data, parse_constant=invalid_constant)
        except (ValueError, UnicodeError):
            raise AdapterError("invalid JSON request")

    @staticmethod
    def _error_payload(error):
        if isinstance(error, ClsEscalatedError):
            return 409, dict(
                error=dict(
                    message=str(error),
                    type="cls_spill_escalated",
                    cls=error.routed,
                )
            )
        status = error.status if isinstance(error, AdapterError) else 502
        message = str(error) if isinstance(error, AdapterError) else "native inference or tool protocol failed"
        err_body = dict(
            message=message,
            type="invalid_request_error" if status < 500 else "server_error",
        )
        if status == 400 and "context_length_exceeded" in message:
            err_body["code"] = "context_length_exceeded"
        return status, dict(error=err_body)

    def _do_cls_post(self):
        backend = self.server.backend
        ticket = None
        try:
            if self.path not in CLS_ENDPOINTS:
                raise AdapterError("unknown endpoint", 404)
            payload = self._read_json_body()
            ticket = backend.acquire_turn(is_disconnected=self._client_disconnected)
            if self.path == "/v1/cls/ingest":
                result = backend.cls_ingest(payload)
            elif self.path == "/v1/cls/load":
                result = backend.cls_load(payload)
            elif self.path == "/v1/cls/diff":
                result = backend.cls_diff(payload)
            elif self.path == "/v1/cls/rollback":
                result = backend.cls_rollback(payload)
            else:
                raise AdapterError("unknown endpoint", 404)
            self.json_response(200, result)
        except (BrokenPipeError, ConnectionError, TimeoutError, OSError):
            pass
        except Exception as error:
            status, body = self._error_payload(error)
            self.json_response(status, body)
        finally:
            if ticket is not None:
                backend.release_turn(ticket)
            self.close_connection = True

    def _do_chat_post(self):
        backend = self.server.backend
        ticket, plan, started, worker = None, None, False, None
        try:
            payload = self._read_json_body()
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

            def run_stream():
                emitted_err = [False]

                def push_event(ev):
                    if ev[0] == "error":
                        emitted_err[0] = True
                    event_queue.put(ev)

                try:
                    backend.execute_stream(plan, push_event)
                except BaseException as err:
                    if not emitted_err[0]:
                        event_queue.put(("error", err))

            worker = threading.Thread(target=run_stream, daemon=True)
            worker.start()

            stream_finished = False
            last_keepalive = time.monotonic()
            while True:
                try:
                    kind, item = event_queue.get(timeout=0.5)
                except queue.Empty:
                    if self._client_disconnected():
                        raise ConnectionResetError("client disconnected")
                    now = time.monotonic()
                    if now - last_keepalive >= q4.KEEPALIVE_SECONDS:
                        self.wfile.write(b": native inference in progress\n\n")
                        self.wfile.flush()
                        last_keepalive = now
                    continue
                last_keepalive = time.monotonic()
                if kind == "chunk":
                    self.wfile.write(format_sse_event(item))
                    self.wfile.flush()
                elif kind == "done":
                    stream_finished = True
                    self.wfile.write(format_sse_done())
                    self.wfile.flush()
                    break
                elif kind == "error":
                    stream_finished = True
                    if isinstance(item, ClsEscalatedError):
                        _, err_obj = self._error_payload(item)
                    else:
                        message = (
                            str(item)
                            if isinstance(item, AdapterError)
                            else "native inference or tool protocol failed"
                        )
                        err_obj = dict(error=dict(message=message))
                    self.wfile.write(format_sse_event(err_obj))
                    self.wfile.write(format_sse_done())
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
                status, body = self._error_payload(error)
                self.json_response(status, body)
        finally:
            if worker is not None and worker.is_alive():
                if stream_finished:
                    worker.join(timeout=q4.SOFT_CANCEL_GRACE_SECONDS)
                if worker.is_alive():
                    if plan is not None and not plan.get("cancelled"):
                        backend.soft_cancel(plan)
                    worker.join(timeout=q4.SOFT_CANCEL_GRACE_SECONDS)
                    if worker.is_alive():
                        backend.abort()
                        worker.join(timeout=10)
            if ticket is not None:
                backend.release_turn(ticket)
            self.close_connection = True

    def do_POST(self):
        if self.path.startswith("/v1/cls/"):
            self._do_cls_post()
            return
        if self.path == "/v1/chat/completions":
            self._do_chat_post()
            return
        super().do_POST()


class LFM3AdapterServer(AdapterServer):
    allow_reuse_address = True

    def __init__(self, address, backend, api_key, max_body=MAX_BODY):
        self.backend, self.api_key, self.max_body = backend, api_key, max_body
        super(AdapterServer, self).__init__(address, LFM3Handler)


# ---- Pure CPU self-test (zero GPU / no nano subprocess) ----

def _build_test_tokenizer():
    """Tiny synthetic byte-level BPE tokenizer covering LFM3 special/tool/vision tokens."""
    vocab = {}
    for b in range(256):
        vocab[_BYTE_TO_UNICODE[b]] = b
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
    add_merge("a", "b")
    add_merge("ab", "c")
    # Duplicate pair tie/override check: later rank wins in tokenizer.zig.
    add_merge("b", "c")
    add_merge("w", "o")
    add_merge("wo", "r")
    add_merge("wor", "l")
    add_merge("worl", "d")
    add_merge("\u0120", "w")  # leading space + w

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


class _FakeSession:
    """In-memory mock matching `session.zig` JSONL request/response, CLS events, and streaming deltas."""

    def __init__(self, command, timeout=30):
        self.command = command
        self.timeout = timeout
        self.requests = []
        self.position = 0
        self.script = []  # queue of (generated_tokens, eos_flag, image_counts_or_None)
        self.cancelled = False
        self.last_cls_routed = None
        self.cls_sessions = {}
        self.cls_route_script = []
        self.cls_observed_files = []
        self.cls_fail_next = None

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        pass

    def cancel(self):
        self.cancelled = True
        return True

    def _respond(self, payload, on_delta=None, on_cls_routed=None):
        self.requests.append(copy.deepcopy(payload))
        self.last_cls_routed = None
        cls_cmd = payload.get("cls_cmd")
        if self.cls_fail_next is not None and cls_cmd is not None:
            err = self.cls_fail_next
            self.cls_fail_next = None
            raise err
        if cls_cmd == "ingest":
            sid = payload["cls_session"]
            repo = payload.get("cls_repo", sid)
            ctx_path = payload["cls_context_file"]
            raw_bytes = Path(ctx_path).read_bytes()
            self.cls_observed_files.append(("ingest", ctx_path, raw_bytes))
            hippo = payload.get("cls_hippo_tokens", 128)
            self.cls_sessions[sid] = dict(repo=repo, hippo_tokens=hippo, generation=1)
            self.position = 0
            return dict(
                id=payload["id"],
                cls_event="ingested",
                cls_session=sid,
                cls_repo=repo,
                context_tokens=len(raw_bytes),
                hippo_tokens=hippo,
                spans_retained=2,
                spans_evicted=0,
                noise_shed_ratio=0.1,
                cold_bytes=2048,
                bloom_popcount=8,
                prefill_ms=1.5,
                saved_bytes=2048 if payload.get("cls_save_path") else None,
            )
        if cls_cmd == "load":
            sid = payload["cls_session"]
            repo = payload.get("cls_repo")
            hippo = 128
            self.cls_sessions[sid] = dict(repo=repo or sid, hippo_tokens=hippo, generation=1)
            return dict(
                id=payload["id"],
                cls_event="loaded",
                cls_session=sid,
                cls_repo=repo,
                context_tokens=512,
                hippo_tokens=hippo,
                spans_retained=2,
                spans_evicted=0,
                noise_shed_ratio=0.1,
                cold_bytes=2048,
                bloom_popcount=8,
                prefill_ms=0.0,
            )
        if cls_cmd == "diff":
            sid = payload["cls_session"]
            repo = payload.get("cls_repo", sid)
            diff_path = payload["cls_diff_file"]
            raw_bytes = Path(diff_path).read_bytes()
            self.cls_observed_files.append(("diff", diff_path, raw_bytes))
            sess = self.cls_sessions.setdefault(sid, dict(repo=repo, hippo_tokens=128, generation=1))
            sess["generation"] += 1
            self.position = 0
            return dict(
                id=payload["id"],
                cls_event="diff_applied",
                cls_session=sid,
                cls_repo=repo,
                diff_tokens=len(raw_bytes),
                hippo_tokens=sess["hippo_tokens"],
                spans_retained=3,
                spans_evicted=0,
                cold_bytes=2176,
                bloom_popcount=10,
                diff_ms=0.8,
                generation=sess["generation"],
                saved_bytes=2176 if payload.get("cls_save_path") else None,
            )
        if cls_cmd == "rollback":
            self.position = 128
            return dict(
                id=payload["id"],
                cls_event="rolled_back",
                rollback_us=12.5,
                cache_pos=self.position,
            )
        if cls_cmd == "query":
            sid = payload["cls_session"]
            repo = payload.get("cls_repo", sid)
            sess = self.cls_sessions.get(sid, dict(repo=repo, hippo_tokens=128, generation=1))
            override = self.cls_route_script.pop(0) if self.cls_route_script else {}
            route = override.get("route", "cls_warm")
            escalated = bool(override.get("escalated", route == "escalate_ol"))
            hippo_pos = override.get("hippo_pos", sess["hippo_tokens"])
            routed = dict(
                id=payload["id"],
                cls_event="routed",
                cls_session=sid,
                cls_repo=repo,
                route=route,
                spill_status=override.get("spill_status", "spill" if escalated else "safe"),
                spill_reason=override.get("spill_reason", "bloom_hit" if escalated else "none"),
                escalated=escalated,
                spill_eval_us=override.get("spill_eval_us", 0.4),
                materialized=override.get("materialized", not escalated),
                materialize_ms=override.get("materialize_ms", 0.0 if escalated else 1.2),
                rollback_us=override.get("rollback_us", 0.0),
                hippo_pos=hippo_pos,
            )
            if _is_cls_strict_escalation(payload, routed):
                routed["hippo_pos"] = 0
                self.last_cls_routed = routed
                if on_cls_routed is not None:
                    on_cls_routed(routed)
                return routed
            self.last_cls_routed = routed
            if on_cls_routed is not None:
                on_cls_routed(routed)
            self.position = routed["hippo_pos"]

        tokens = payload["tokens"]
        if payload.get("reset") and cls_cmd != "query":
            self.position = 0
        before = self.position
        images = payload.get("images") or []
        gen, eos, counts = self.script.pop(0) if self.script else ([], False, None)
        prefill_len = len(tokens)
        if images:
            assert counts is not None and len(counts) == len(images)
            prefill_len = len(tokens) - len(images) + sum(counts)
        if on_delta is not None:
            for idx, tok in enumerate(gen):
                is_last_eos = eos and idx == len(gen) - 1
                on_delta(tok, is_last_eos)
        self.position = before + prefill_len + len(gen)
        return dict(
            id=payload["id"],
            tokens=list(gen),
            eos=bool(eos),
            cancelled=False,
            cache_before=before,
            cache_after=self.position,
            prefill_tokens=prefill_len,
            decode_forward_tokens=len(gen),
            reused_prefix_tokens=before,
            prefill_seconds=0.01,
            decode_seconds=0.02,
            kv_allocated_bytes=4096,
            kv_valid_bytes=1024,
            kv_storage="fp32",
            speculative_batches=0,
            speculative_proposed=0,
            speculative_accepted=0,
            prefill_forwards=1,
            dispatches=1,
            prefill_logits=None,
            final_logits=None,
            image_token_counts=counts if images else None,
        )

    def request(self, payload, on_cls_routed=None):
        return self._respond(payload, on_cls_routed=on_cls_routed)

    def request_stream(self, payload, on_delta=None, on_cls_routed=None):
        return self._respond(payload, on_delta=on_delta, on_cls_routed=on_cls_routed)

    def close(self, graceful=True):
        pass


def self_test():
    tok = _build_test_tokenizer()

    # 1. Pre-tokenizer splitting & Unicode White_Space parity with tokenizer.zig.
    def split_all(s):
        out, i = [], 0
        while i < len(s):
            j = _llama3_piece_end(s, i)
            out.append(s[i:j])
            i = j
        return out

    assert split_all("don't stop's 'LL") == ["don", "'t", " stop", "'s", " '", "LL"]
    assert split_all("abc12345!\r\n  x") == ["abc", "123", "45", "!\r\n", " ", " x"]
    assert split_all("a\x1cb") == ["a", "\x1cb"]  # 0x1c is NOT Unicode White_Space.
    assert split_all("a\u017fb") == ["a\u017fb"]  # U+017F is a letter inside word.
    assert split_all("'\u017fx") == ["'\u017f", "x"]  # Long s folds to 's in contraction.

    # 2. Pure-stdlib BPE + special token splitting + UTF-8 round-trip.
    sample = f"{BOS_TOKEN}{IM_START}user\nhello world \U0001f680{IM_END}"
    ids = tok.encode(sample)
    assert ids[0] == 124894 and ids[1] == 124899 and ids[-1] == 124900
    assert tok.decode(ids, skip_special_tokens=False) == sample
    assert tok.decode(ids, skip_special_tokens=True) == "user\nhello world \U0001f680"
    assert tok.convert_tokens_to_ids(IMAGE_PLACEHOLDER) == 125030
    assert tok.convert_tokens_to_ids(THINK_CLOSE) == 124902

    # 3. Chat template parity with lfm3.zig & chat_template.jinja.
    one = render_lfm3_prompt([{"role": "user", "content": " hi "}], enable_thinking=False)
    assert one == "<|startoftext|><|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think></think>"
    with_sys = render_lfm3_prompt(
        [{"role": "system", "content": "  S\n"}, {"role": "user", "content": "u"}],
        enable_thinking=True,
    )
    assert with_sys == "<|startoftext|><|im_start|>system\nS<|im_end|>\n<|im_start|>user\nu<|im_end|>\n<|im_start|>assistant\n<think>"
    empty_sys = render_lfm3_prompt([{"role": "system", "content": "   "}, {"role": "user", "content": "u"}])
    assert "<|im_start|>system" not in empty_sys
    hidden = render_lfm3_prompt(
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "<think>x</think>  y "},
            {"role": "user", "content": "r"},
        ],
        add_generation_prompt=False,
    )
    assert "<|im_start|>assistant\n<think></think>y<|im_end|>\n" in hidden
    kept = render_lfm3_prompt(
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "reasoning_content": "plan", "content": "y"},
        ],
        add_generation_prompt=False,
    )
    assert "<|im_start|>assistant\n<think>plan</think>y<|im_end|>\n" in kept

    # Tools injection, tool_calls rendering, tool_response wrapping & merging.
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Lookup weather",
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
        },
        {
            "type": "function",
            "function": {"name": "deferred_fn", "defer_loading": True, "parameters": {"type": "object"}},
        },
    ]
    tool_prompt = render_lfm3_prompt(
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Weather?"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 3, "metric": True}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "Sunny"},
            {"role": "tool", "tool_call_id": "c1", "content": "22C"},
        ],
        tools=tools,
        enable_thinking=False,
    )
    assert "<tools>\n" in tool_prompt and "deferred_fn" not in tool_prompt
    assert "Be brief.\n\n<tools>\n" in tool_prompt
    assert "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=metric>\ntrue\n</parameter>\n</function>\n</tool_call>" in tool_prompt
    assert "<tool_response>\nSunny\n22C\n</tool_response><|im_end|>\n" in tool_prompt
    # Adjacent text parts concatenate without injecting "\n".
    norm_txt = normalize_lfm3_messages([{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}])
    assert norm_txt[0]["content"] == "ab"

    # 4. <think> splitting + <tool_call> parsing (non-streaming + streaming).
    raw_call = (
        "checking</think>Sure!\n"
        "<tool_call>\n<function=get_weather>\n"
        "<parameter=city>\nParis\n</parameter>\n"
        "<parameter=days>\n3\n</parameter>\n"
        "<parameter=metric>\ntrue\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    parsed = proto.parse_completion(raw_call, tools, stopped=True, thinking_prefilled=True)
    assert parsed["finish_reason"] == "tool_calls"
    assert parsed["reasoning_content"] == "checking"
    assert parsed["content"] == "Sure!\n"
    assert len(parsed["tool_calls"]) == 1
    args_obj = json.loads(parsed["tool_calls"][0]["function"]["arguments"])
    assert args_obj == {"city": "Paris", "days": 3, "metric": True}

    bad = proto.parse_completion(
        "<tool_call>\n<function=unknown_fn>\n</function>\n</tool_call>",
        tools,
        stopped=True,
        thinking_prefilled=False,
    )
    assert bad["finish_reason"] == "stop" and bad["tool_calls"] == [] and bad["invalid_calls"]

    splitter = q4.IncrementalQwen4Splitter(
        tok, thinking_prefilled=True, stop_sequences=("STOP!",), tools=tools, call_id_prefix="call_t_"
    )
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
    assert got_tc and got_tc[0]["function"]["name"] == "get_weather"
    assert json.loads("".join(item["function"]["arguments"] for item in got_tc)) == args_obj

    # Stop sequence trimming in streaming splitter.
    stop_splitter = q4.IncrementalQwen4Splitter(tok, thinking_prefilled=False, stop_sequences=("STOP!",))
    stop_out = []
    for tid in tok.encode("hello world STOP! ignored"):
        for field, val in stop_splitter.feed_token(tid, False):
            if field == "content":
                stop_out.append(val)
    assert stop_splitter.stopped_by_sequence
    assert "".join(stop_out) == "hello world "

    # 5. Multimodal image extraction + placeholder rendering + byte-change invalidation.
    png_a = base64.b64encode(b"\x89PNG\r\n\x1a\nAAAA").decode("ascii")
    data_uri = f"data:image/png;base64,{png_a}"
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tf.write(b"\x89PNG\r\n\x1a\nFILE1")
        local_img = tf.name
    try:
        mm_msgs = normalize_lfm3_messages([
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri, "detail": "low"}},
                    {"type": "image_url", "image_url": {"url": f"file://{local_img}"}},
                    {"type": "text", "text": "describe"},
                ],
            }
        ])
        imgs = extract_images(mm_msgs)
        assert len(imgs) == 2 and imgs[0]["detail"] == "low"
        mm_prompt = render_lfm3_prompt(mm_msgs, enable_thinking=False)
        assert "<|vision_start|><|image|><|vision_end|><|vision_start|><|image|><|vision_end|>describe" in mm_prompt
        fp1 = _image_fingerprint(local_img)
        Path(local_img).write_bytes(b"\x89PNG\r\n\x1a\nFILE2")
        fp2 = _image_fingerprint(local_img)
        assert fp1 != fp2

        # Validation rejects bad/non-lowercase image schemes, query/fragment, system images, bad base64.
        for bad_msgs in (
            [{"role": "system", "content": [{"type": "image_url", "image_url": {"url": data_uri}}]}, {"role": "user", "content": "hi"}],
            [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "javascript:alert(1)"}}]}],
            [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png,raw"}}]}],
            [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"DATA:image/png;base64,{png_a}"}}]}],
            [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"File://{local_img}"}}]}],
            [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "HTTP://example.com/a.png"}}]}],
            [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "HTTPS://example.com/a.png"}}]}],
            [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"file://{local_img}?x=1"}}]}],
            [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"file://{local_img}#frag"}}]}],
            [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"file://{local_img}?"}}]}],
            [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "file://relative/a.png"}}]}],
            [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,not!b64!"}}]}],
        ):
            try:
                normalize_lfm3_messages(bad_msgs)
            except AdapterError:
                pass
            else:
                raise AssertionError(f"expected AdapterError for {bad_msgs!r}")

        # M4: percent-encoded # in file:// and ASCII whitespace inside valid base64 are accepted.
        assert _file_uri_to_path("file:///tmp/img%231.png") == "/tmp/img#1.png"
        wrapped_uri = f"data:image/png;base64,{png_a[:6]}\n {png_a[6:]}"
        assert _image_fingerprint(wrapped_uri) == _image_fingerprint(data_uri)

        # M1: non-loopback auth + image scheme policies + local file size cap (no path leak).
        assert is_loopback_host("127.0.0.1") and is_loopback_host("::1") and is_loopback_host("localhost")
        assert not is_loopback_host("0.0.0.0")
        assert resolve_api_key("127.0.0.1", {}) == "local"
        assert resolve_api_key("0.0.0.0", {"NANOATTENTION_API_KEY": "secret-key"}) == "secret-key"
        for bad_env in ({}, {"NANOATTENTION_API_KEY": ""}, {"NANOATTENTION_API_KEY": "local"}):
            try:
                resolve_api_key("0.0.0.0", bad_env)
            except ValueError:
                pass
            else:
                raise AssertionError(f"expected ValueError for non-loopback env {bad_env!r}")
        for denied_url, kw in (
            (local_img, dict(allow_local=False, allow_remote=False)),
            (f"file://{local_img}", dict(allow_local=False, allow_remote=True)),
            ("https://example.com/a.png", dict(allow_local=True, allow_remote=False)),
        ):
            try:
                _image_fingerprint(denied_url, **kw)
            except AdapterError as exc:
                assert exc.status == 400
            else:
                raise AssertionError(f"expected AdapterError for denied URL {denied_url!r}")
        try:
            _image_fingerprint(local_img, max_bytes=4)
        except AdapterError as exc:
            assert exc.status == 400 and local_img not in str(exc)
        else:
            raise AssertionError("expected size-limit AdapterError")
        try:
            _image_fingerprint("/nonexistent/secret/dir/img.png")
        except AdapterError as exc:
            assert "/nonexistent" not in str(exc)
        else:
            raise AssertionError("expected inaccessible-file AdapterError")

        # 6. CLI command generation & option validation.
        cmd = native_command("/bin/nano", "/models/lfm3", 8192, knobs="lfm3", draft="/models/d1", tree_nodes=7)
        assert cmd == [
            "/bin/nano", "session", "/models/lfm3", "--context", "8192",
            "--knobs", "lfm3", "--draft", "/models/d1", "--tree", "--tree-nodes", "7",
        ]
        try:
            native_command("/bin/nano", "/models/lfm3", 8192, draft="/models/d1", tree_nodes=32)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError for tree_nodes=32")

        # M5: family-accurate /v1/models aliases.
        aliases = derive_model_aliases("/models/LFM3-VL-2B-MLX-4bit", has_vision=True)
        assert aliases == ("LFM3-VL-2B-MLX-4bit", "lfm3", "lfm3-vl", "lfm3-vl-2b")
        text_aliases = derive_model_aliases("/models/LFM3-1.7B-MLX-4bit", has_vision=False)
        assert text_aliases == ("LFM3-1.7B-MLX-4bit", "lfm3", "lfm3-1.7b")

        # L4: small-context warm-up scaling.
        assert _default_warm_tokens(4) == 0
        assert _default_warm_tokens(8) == 0
        assert _default_warm_tokens(32) == 24
        assert _default_warm_tokens(68) == 60
        assert _default_warm_tokens(8192) == q4.WARM_TOKENS

        # Thinking overrides & L2 empty/null tool_calls arguments rewrite.
        _, _, _, et, _, _, _, _, _, _ = validate_lfm3_options(
            {"model": "lfm3", "messages": [{"role": "user", "content": "hi"}]},
            256,
            aliases,
            default_enable_thinking=False,
        )
        assert et is False
        l2_msgs, _, _, _, _, _, _, _, _, _ = validate_lfm3_options(
            {
                "model": "lfm3",
                "messages": [
                    {"role": "user", "content": "go"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "c1", "type": "function", "function": {"name": "noop", "arguments": ""}},
                            {"id": "c2", "type": "function", "function": {"name": "noop", "arguments": "null"}},
                        ],
                    },
                    {"role": "tool", "tool_call_id": "c1", "content": "ok"},
                    {"role": "tool", "tool_call_id": "c2", "content": "ok"},
                ],
            },
            256,
            aliases,
        )
        assert l2_msgs[1]["tool_calls"][0]["function"]["arguments"] == {}
        assert l2_msgs[1]["tool_calls"][1]["function"]["arguments"] == {}
        _, _, _, et, _, _, _, _, _, _ = validate_lfm3_options(
            {
                "model": "lfm3-1.7b",
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"enable_thinking": True},
                "max_completion_tokens": 64,
            },
            256,
            text_aliases,
            default_enable_thinking=False,
        )
        assert et is True
        _, _, _, et, _, _, _, _, _, _ = validate_lfm3_options(
            {"model": "lfm3-vl-2b", "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "high"},
            256,
            aliases,
            default_enable_thinking=False,
        )
        assert et is True
        _, _, _, et, _, _, _, _, _, _ = validate_lfm3_options(
            {"model": "lfm3-vl", "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "off"},
            256,
            aliases,
            default_enable_thinking=True,
        )
        assert et is False

        # L3: assistant signature strips reasoning_content, reasoning, and thinking.
        assert _assistant_signature(
            {"role": "assistant", "content": "hi", "reasoning_content": "a", "reasoning": "b", "thinking": "c"}
        ) == {"role": "assistant", "content": "hi"}

        # 7. Incremental prefix reuse + multimodal expansion + SSE framing.
        backend = LFM3Backend(
            tok,
            cmd,
            context=2048,
            eos=[124900],
            vocab_size=128000,
            maximum=256,
            worker_factory=_FakeSession,
            model_id=aliases[0],
            model_aliases=aliases,
            has_vision=True,
            warm_tokens=0,
        )
        Path(local_img).write_bytes(b"\x89PNG\r\n\x1a\nFILE1")
        t1_payload = {
            "model": "lfm3-vl-2b",
            "stream": True,
            "stream_options": {"include_usage": True},
            "stop": ["END!"],
            "temperature": 0.2,
            "top_p": 0.9,
            "top_k": 40,
            "seed": 42,
            "max_tokens": 32,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": local_img}},
                        {"type": "text", "text": "hello"},
                    ],
                }
            ],
        }
        backend.worker = _FakeSession(cmd)
        t1_reply = tok.encode("hi there") + [124900]
        backend.worker.script.append((t1_reply, True, [4]))
        events = []
        p1 = backend.prepare(t1_payload)
        assert p1["reset"] is True and p1["reused"] == 0 and len(p1["suffix_images"]) == 1
        res1 = backend.execute_stream(p1, events.append)
        sse_lines = []
        for kind, item in events:
            if kind == "chunk":
                sse_lines.append(format_sse_event(item))
            elif kind == "done":
                sse_lines.append(format_sse_done())
        assert sse_lines[-1] == b"data: [DONE]\n\n"
        assert all(line.startswith(b"data: ") and line.endswith(b"\n\n") for line in sse_lines)
        assert res1["choices"][0]["message"]["content"] == "hi there"
        assert res1["model"] == "lfm3-vl-2b"
        assert "tree" not in backend.worker.requests[0]
        assert backend.worker.requests[0]["images"] == [local_img]
        assert len(backend.cached_images) == 1 and backend.cached_images[0][1] == 4

        # Turn 2 with unchanged image reuses expanded KV prefix and omits `images`.
        t2_payload = {
            "model": "lfm3-vl-2b",
            "max_tokens": 32,
            "messages": t1_payload["messages"]
            + [
                {"role": "assistant", "content": "hi there"},
                {"role": "user", "content": "more"},
            ],
        }
        # L3: splice reuse ignores reasoning/thinking keys on the echoed assistant turn.
        t2_with_reasoning = {
            "model": "lfm3-vl-2b",
            "max_tokens": 32,
            "messages": t1_payload["messages"]
            + [
                {"role": "assistant", "content": "hi there", "reasoning": "r", "thinking": "t"},
                {"role": "user", "content": "more"},
            ],
        }
        p_r = backend.prepare(t2_with_reasoning)
        assert p_r["reset"] is False and p_r["reused"] == len(backend.cached_ids)

        p2 = backend.prepare(t2_payload)
        assert p2["reset"] is False and p2["reused"] == len(backend.cached_ids)
        assert p2["suffix_images"] == []
        t2_reply = tok.encode("world") + [124900]
        backend.worker.script.append((t2_reply, True, None))
        res2 = backend.execute(p2)
        assert res2["nanoattention"]["cache_reset"] is False
        assert res2["nanoattention"]["reused_prefix_tokens"] == len(p1["ids"]) + len(t1_reply)
        assert "images" not in backend.worker.requests[1]

        # Turn 3 with mutated image bytes MUST reset and re-send image.
        Path(local_img).write_bytes(b"\x89PNG\r\n\x1a\nFILE_CHANGED")
        p3 = backend.prepare(t2_payload)
        assert p3["reset"] is True and p3["reused"] == 0 and len(p3["suffix_images"]) == 1

        # L3: _finalize_turn handles 4096-msg history without re-normalizing the whole conversation.
        Path(local_img).write_bytes(b"\x89PNG\r\n\x1a\nFILE1")
        big_plan = dict(backend.prepare({
            "model": "lfm3-vl-2b",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 16,
        }))
        big_plan["reordered_messages"] = [{"role": "user", "content": "x"}] * 4096
        big_reply = tok.encode("ok") + [124900]
        backend.worker.script.append((big_reply, True, None))
        big_resp = backend.worker._respond(
            dict(id=999, tokens=big_plan["suffix"], max_tokens=16, reset=True),
        )
        big_out, _ = backend._finalize_turn(
            big_plan, big_resp, big_reply, 0.01, 0.02, 0.0, "chatcmpl-big"
        )
        assert big_out["choices"][0]["message"]["content"] == "ok"

        # M2: headroom <= 0 and 0 < headroom < budget split before trailing non-image tokens.
        mm_headroom_backend = LFM3Backend(
            tok,
            cmd,
            context=1024,
            eos=[124900],
            vocab_size=128000,
            maximum=512,
            worker_factory=_FakeSession,
            model_id=aliases[0],
            model_aliases=aliases,
            has_vision=True,
            max_image_tokens=1024,
            warm_tokens=0,
        )
        mm_headroom_backend.worker = _FakeSession(cmd)
        mm_req = {
            "model": "lfm3-vl-2b",
            "max_tokens": 200,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": local_img}},
                        {"type": "text", "text": "describe"},
                    ],
                }
            ],
        }
        p_h0 = mm_headroom_backend.prepare(mm_req)
        assert p_h0["split_tail_for_image_budget"] is True
        mm_reply = tok.encode("ok") + [124900]
        mm_headroom_backend.worker.script.append(([], False, [64]))
        mm_headroom_backend.worker.script.append((mm_reply, True, None))
        r_h0 = mm_headroom_backend.execute(p_h0)
        assert len(mm_headroom_backend.worker.requests) == 2
        assert mm_headroom_backend.worker.requests[0]["max_tokens"] == 0
        assert mm_headroom_backend.worker.requests[0]["images"] == [local_img]
        assert mm_headroom_backend.worker.requests[1]["max_tokens"] == 200
        assert "images" not in mm_headroom_backend.worker.requests[1]
        assert r_h0["choices"][0]["message"]["content"] == "ok"

        # M2: recomputed remaining clamps budget when image leaves fewer tokens than requested.
        mm_clamp_backend = LFM3Backend(
            tok,
            cmd,
            context=120,
            eos=[124900],
            vocab_size=128000,
            maximum=200,
            worker_factory=_FakeSession,
            model_id=aliases[0],
            model_aliases=aliases,
            has_vision=True,
            max_image_tokens=1024,
            warm_tokens=0,
        )
        mm_clamp_backend.worker = _FakeSession(cmd)
        p_hc = mm_clamp_backend.prepare(mm_req)
        assert p_hc["split_tail_for_image_budget"] is True
        raw_suffix_len = len(p_hc["suffix"])
        mm_clamp_backend.worker.script.append(([], False, [40]))
        mm_clamp_backend.worker.script.append((mm_reply, True, None))
        mm_clamp_backend.execute(p_hc)
        assert mm_clamp_backend.worker.requests[1]["max_tokens"] == 120 - (raw_suffix_len - 1 + 40)

        # M2: exact overflow after image expansion raises 400 context_length_exceeded and aborts.
        mm_ovf_backend = LFM3Backend(
            tok,
            cmd,
            context=100,
            eos=[124900],
            vocab_size=128000,
            maximum=200,
            worker_factory=_FakeSession,
            model_id=aliases[0],
            model_aliases=aliases,
            has_vision=True,
            max_image_tokens=1024,
            warm_tokens=0,
        )
        mm_ovf_backend.worker = _FakeSession(cmd)
        p_ho = mm_ovf_backend.prepare(mm_req)
        ovf_c0_len = p_ho["suffix"].index(125030) + 1
        # Fits inside c0 alone (<= context=100), overflows once trailing non-image chunk c1 is added.
        ovf_count = 100 - (ovf_c0_len - 1)
        assert ovf_count > 0
        mm_ovf_backend.worker.script.append(([], False, [ovf_count]))
        try:
            mm_ovf_backend.execute(p_ho)
        except AdapterError as exc:
            assert exc.status == 400 and "context_length_exceeded" in str(exc)
            assert mm_ovf_backend.worker is None and mm_ovf_backend.needs_reset is True
        else:
            raise AssertionError("expected context_length_exceeded AdapterError")

        # M3: literal <|image|> on text-only checkpoints passes through untouched.
        txt_backend = LFM3Backend(
            tok,
            cmd,
            context=2048,
            eos=[124900],
            vocab_size=128000,
            maximum=256,
            worker_factory=_FakeSession,
            model_id=text_aliases[0],
            model_aliases=text_aliases,
            has_vision=False,
            warm_tokens=0,
        )
        txt_backend.worker = _FakeSession(cmd)
        p_lit = txt_backend.prepare({
            "model": "lfm3-1.7b",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": f"literal {IMAGE_PLACEHOLDER} token"}],
        })
        assert 125030 in p_lit["ids"] and p_lit["suffix_images"] == []
        txt_backend.worker.script.append((tok.encode("saw it") + [124900], True, None))
        r_lit = txt_backend.execute(p_lit)
        assert r_lit["choices"][0]["message"]["content"] == "saw it"
        assert "images" not in txt_backend.worker.requests[0]

        # Stop-sequence trimming (non-streaming).
        stop_payload = {
            "model": "lfm3",
            "stop": ["STOP!"],
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 32,
        }
        p_stop = backend.prepare(stop_payload)
        backend.worker = _FakeSession(cmd)
        backend.worker.script.append((tok.encode("alpha STOP! beta") + [124900], True, None))
        r_stop = backend.execute(p_stop)
        assert r_stop["choices"][0]["message"]["content"] == "alpha "
        assert r_stop["choices"][0]["finish_reason"] == "stop"

        # Invalid unknown model rejected.
        try:
            validate_lfm3_options(
                {"model": "not-lfm3", "messages": [{"role": "user", "content": "hi"}]},
                256,
                aliases,
            )
        except AdapterError:
            pass
        else:
            raise AssertionError("expected AdapterError for unknown model")

        # 8. DRY + loop-breaker sampling validation, breaker resolution, forwarding, and cycle breaker.
        default_smp = q4.extract_sampling_options({})
        assert default_smp["dry_multiplier"] == 0.0
        assert default_smp["dry_base"] == 1.75
        assert default_smp["dry_allowed_length"] == 2
        assert default_smp["dry_penalty_last_n"] == 512
        assert default_smp["dry_sequence_breakers"] is None
        assert default_smp["loop_breaker_repeats"] == 0

        extra_smp = q4.extract_sampling_options({
            "dry_multiplier": 0.9,
            "extra_body": {
                "dry_multiplier": 0.2,
                "dry_base": 2.0,
                "dry_allowed_length": 3,
                "dry_penalty_last_n": 256,
                "dry_sequence_breakers": ["\n", ":"],
                "loop_breaker_repeats": 4,
            },
        })
        assert extra_smp["dry_multiplier"] == 0.9  # top-level overrides extra_body
        assert extra_smp["dry_base"] == 2.0
        assert extra_smp["dry_allowed_length"] == 3
        assert extra_smp["dry_penalty_last_n"] == 256
        assert extra_smp["dry_sequence_breakers"] == ["\n", ":"]
        assert extra_smp["loop_breaker_repeats"] == 4
        assert q4.extract_sampling_options({"dry_sequence_breakers": []})["dry_sequence_breakers"] == []
        assert q4.extract_sampling_options({"dry_penalty_last_n": 0})["dry_penalty_last_n"] == 0

        for bad_smp in (
            {"dry_multiplier": -0.1},
            {"dry_multiplier": float("nan")},
            {"dry_multiplier": float("inf")},
            {"dry_multiplier": True},
            {"dry_multiplier": "0.8"},
            {"dry_base": 0.99},
            {"dry_base": 0},
            {"dry_base": float("inf")},
            {"dry_base": False},
            {"dry_allowed_length": 0},
            {"dry_allowed_length": -1},
            {"dry_allowed_length": 1.5},
            {"dry_allowed_length": True},
            {"dry_allowed_length": 0x100000000},
            {"dry_penalty_last_n": -1},
            {"dry_penalty_last_n": 1.5},
            {"dry_penalty_last_n": False},
            {"dry_penalty_last_n": 0x100000000},
            {"dry_sequence_breakers": "\n"},
            {"dry_sequence_breakers": [""]},
            {"dry_sequence_breakers": ["\n", 123]},
            {"dry_sequence_breakers": ["a"] * 65},
            {"loop_breaker_repeats": 1},
            {"loop_breaker_repeats": 2},
            {"loop_breaker_repeats": -2},
            {"loop_breaker_repeats": True},
            {"loop_breaker_repeats": 2.0},
            {"loop_breaker_repeats": 0x100000000},
        ):
            try:
                q4.extract_sampling_options(bad_smp)
            except AdapterError:
                pass
            else:
                raise AssertionError(f"expected AdapterError for sampling {bad_smp!r}")

        # Qwen4 validator fails loud on non-default DRY / loop-breaker options.
        for q4_bad in (
            {"model": "flint", "messages": [{"role": "user", "content": "hi"}], "extra_body": {"dry_multiplier": 0.8}},
            {"model": "flint", "messages": [{"role": "user", "content": "hi"}], "loop_breaker_repeats": 4},
        ):
            try:
                q4.validate_qwen4_options(q4_bad, 256)
            except AdapterError:
                pass
            else:
                raise AssertionError(f"expected q4 AdapterError for {q4_bad!r}")

        expected_default_breakers = sorted({
            tids[0]
            for s in DEFAULT_DRY_BREAKERS
            for tids in (tok.encode(s, add_special_tokens=False),)
            if len(tids) == 1
        })
        assert resolve_dry_breakers(tok, vocab_size=128000) == expected_default_breakers
        assert resolve_dry_breakers(tok, ["\n", "\n", ":"]) == sorted(
            set(tok.encode("\n", add_special_tokens=False))
            | set(tok.encode(":", add_special_tokens=False))
        )
        # Multi-token breaker ": " must NOT explode into bare space " ".
        multi_ids = resolve_dry_breakers(tok, [": ", "\n"], vocab_size=128000)
        assert multi_ids == [ord("\n")]
        assert ord(" ") not in multi_ids
        assert resolve_dry_breakers(tok, ["\n"], vocab_size=ord("\n")) == []

        # Default greedy request omits DRY & loop_breaker_repeats from native JSON.
        dry_backend = LFM3Backend(
            tok,
            cmd,
            context=2048,
            eos=[124900],
            vocab_size=128000,
            maximum=256,
            worker_factory=_FakeSession,
            model_id=text_aliases[0],
            model_aliases=text_aliases,
            has_vision=False,
            warm_tokens=0,
        )
        dry_backend.worker = _FakeSession(cmd)
        p_def = dry_backend.prepare({
            "model": "lfm3-1.7b",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}],
        })
        dry_backend.worker.script.append((tok.encode("ok") + [124900], True, None))
        dry_backend.execute(p_def)
        for dry_key in (
            "dry_multiplier",
            "dry_base",
            "dry_allowed_length",
            "dry_penalty_last_n",
            "dry_breakers",
            "loop_breaker_repeats",
        ):
            assert dry_key not in dry_backend.worker.requests[-1]

        # Non-default DRY + loop_breaker_repeats forwarded into native JSON and sampling_params.
        p_dry = dry_backend.prepare({
            "model": "lfm3-1.7b",
            "max_tokens": 64,
            "dry_multiplier": 0.8,
            "dry_base": 2.0,
            "dry_allowed_length": 3,
            "dry_penalty_last_n": 128,
            "dry_sequence_breakers": ["\n", ":"],
            "loop_breaker_repeats": 4,
            "messages": [{"role": "user", "content": "hi"}],
        })
        dry_backend.worker.script.append((tok.encode("ok") + [124900], True, None))
        r_dry = dry_backend.execute(p_dry)
        sent_dry = dry_backend.worker.requests[-1]
        expected_custom_breakers = resolve_dry_breakers(tok, ["\n", ":"])
        assert sent_dry["dry_multiplier"] == 0.8
        assert sent_dry["dry_base"] == 2.0
        assert sent_dry["dry_allowed_length"] == 3
        assert sent_dry["dry_penalty_last_n"] == 128
        assert sent_dry["dry_breakers"] == expected_custom_breakers
        assert sent_dry["loop_breaker_repeats"] == 4
        sp_meta = r_dry["nanoattention"]["sampling_params"]
        assert sp_meta["dry_multiplier"] == 0.8
        assert sp_meta["dry_base"] == 2.0
        assert sp_meta["dry_allowed_length"] == 3
        assert sp_meta["dry_penalty_last_n"] == 128
        assert sp_meta["dry_sequence_breakers"] == ["\n", ":"]
        assert sp_meta["dry_breakers"] == expected_custom_breakers
        assert sp_meta["loop_breaker_repeats"] == 4
        assert r_dry["nanoattention"]["sampling"] != "greedy"

        # detect_tail_cycle positive (5-token period x 6) and negative cases.
        cyc5 = [10, 20, 30, 40, 50]
        assert detect_tail_cycle(cyc5 * 6, 6) == 5
        assert detect_tail_cycle([99, 98] + cyc5 * 6, 6) == 5
        assert detect_tail_cycle(cyc5 * 5, 6) is None
        assert detect_tail_cycle(cyc5 * 5 + [10, 20, 30, 40, 99], 6) is None
        assert detect_tail_cycle(cyc5 * 6, 1) is None

        # Hard circuit breaker cancels worker, poisons KV reset flag, stops cleanly (sync + stream).
        p_cyc = dry_backend.prepare({
            "model": "lfm3-1.7b",
            "max_tokens": 64,
            "loop_breaker_repeats": 4,
            "messages": [{"role": "user", "content": "repeat"}],
        })
        dry_backend.worker = _FakeSession(cmd)
        dry_backend.worker.script.append((cyc5 * 6 + [124900], True, None))
        rec_before = len(dry_backend.records)
        r_cyc = dry_backend.execute(p_cyc)
        assert dry_backend.worker.cancelled is True
        assert dry_backend.needs_reset is True
        assert dry_backend.cached_ids == []
        assert r_cyc["choices"][0]["finish_reason"] == "stop"
        assert r_cyc["nanoattention"]["cycle_broken"] is True
        assert r_cyc["nanoattention"]["sampling"] != "greedy"
        assert "committed_ids" not in p_cyc
        assert len(dry_backend.records) == rec_before

        p_cyc_s = dry_backend.prepare({
            "model": "lfm3-1.7b",
            "stream": True,
            "max_tokens": 64,
            "loop_breaker_repeats": 4,
            "messages": [{"role": "user", "content": "repeat stream"}],
        })
        dry_backend.worker = _FakeSession(cmd)
        dry_backend.worker.script.append((cyc5 * 6 + [124900], True, None))
        cyc_events = []
        r_cyc_s = dry_backend.execute_stream(p_cyc_s, cyc_events.append)
        assert dry_backend.worker.cancelled is True
        assert dry_backend.needs_reset is True
        assert r_cyc_s["choices"][0]["finish_reason"] == "stop"
        assert r_cyc_s["nanoattention"]["cycle_broken"] is True
        assert cyc_events[-1][0] == "done"

        # 9. CLS O(1) KV cache wire protocol (`ClsStreamingNativeSession`), endpoints & chat routing.
        # 9a. Direct pipe-backed wire test of `ClsStreamingNativeSession` (zero subprocess).
        class _FakePipeProc:
            def __init__(self, lines):
                self.stdin = io.StringIO()
                self.stdout = io.StringIO("".join(json.dumps(x) + "\n" for x in lines))
                self.pid = 999999
                self.returncode = None

            def poll(self):
                return self.returncode

            def terminate(self):
                self.returncode = 0

            def wait(self, timeout=None):
                self.returncode = 0
                return 0

            def kill(self):
                self.returncode = -9

        # Verify warm sync (routed + response), warm stream (routed + deltas + response),
        # strict escalation (1 line only, returns immediately without blocking/EOF),
        # and non-strict escalated (cls_strict=False + route=cls_warm reads response).
        wire_routed_warm = dict(
            id=1, cls_event="routed", cls_session="s1", cls_repo="s1",
            route="cls_warm", spill_status="safe", spill_reason="none",
            escalated=False, spill_eval_us=0.3, materialized=True,
            materialize_ms=1.0, rollback_us=0.0, hippo_pos=64,
        )
        wire_resp_1 = dict(
            id=1, tokens=[65, 124900], eos=True, cancelled=False,
            cache_before=64, cache_after=70, prefill_tokens=4, decode_forward_tokens=2,
            reused_prefix_tokens=64, prefill_seconds=0.01, decode_seconds=0.01,
            kv_allocated_bytes=4096, kv_valid_bytes=1024, kv_storage="fp32",
            speculative_batches=0, speculative_proposed=0, speculative_accepted=0,
            prefill_forwards=1, dispatches=1, prefill_logits=None, final_logits=None,
        )
        wire_routed_esc = dict(
            id=2, cls_event="routed", cls_session="s1", cls_repo="s1",
            route="escalate_ol", spill_status="spill", spill_reason="bloom_hit",
            escalated=True, spill_eval_us=0.2, materialized=False,
            materialize_ms=0.0, rollback_us=0.0, hippo_pos=0,
        )
        wire_routed_nonstrict = dict(
            id=3, cls_event="routed", cls_session="s1", cls_repo="s1",
            route="cls_warm", spill_status="spill", spill_reason="bloom_hit",
            escalated=True, spill_eval_us=0.2, materialized=True,
            materialize_ms=1.1, rollback_us=0.0, hippo_pos=64,
        )
        wire_resp_3 = dict(wire_resp_1, id=3)

        pipe_lines = [
            wire_routed_warm,
            wire_resp_1,
            wire_routed_esc,  # No second line follows!
            wire_routed_nonstrict,
            dict(id=3, delta=65, eos=False),
            dict(id=3, delta=124900, eos=True),
            wire_resp_3,
        ]
        wire_sess = ClsStreamingNativeSession(
            cmd, timeout=5, popen=lambda *a, **kw: _FakePipeProc(pipe_lines)
        )
        with wire_sess:
            seen_routed = []
            r_w1 = wire_sess.request(
                dict(id=1, cls_cmd="query", cls_session="s1", cls_strict=True, tokens=[1, 2, 3, 4]),
                on_cls_routed=seen_routed.append,
            )
            assert r_w1 == wire_resp_1 and seen_routed[-1] == wire_routed_warm
            assert wire_sess.last_cls_routed == wire_routed_warm

            r_w2 = wire_sess.request(
                dict(id=2, cls_cmd="query", cls_session="s1", cls_strict=True, tokens=[1, 2, 3, 4]),
                on_cls_routed=seen_routed.append,
            )
            assert r_w2 == wire_routed_esc and seen_routed[-1] == wire_routed_esc

            seen_deltas = []
            r_w3 = wire_sess.request_stream(
                dict(id=3, cls_cmd="query", cls_session="s1", cls_strict=False, tokens=[1, 2, 3, 4], stream=True),
                on_delta=lambda t, e: seen_deltas.append((t, e)),
                on_cls_routed=seen_routed.append,
            )
            assert r_w3 == wire_resp_3 and seen_deltas == [(65, False), (124900, True)]
            assert seen_routed[-1] == wire_routed_nonstrict

        # 9b. Live loopback HTTP test of `LFM3AdapterServer` (`GET /health`, `/v1/cls/*`, `/v1/chat/completions`).
        cls_backend = LFM3Backend(
            tok,
            cmd,
            context=2048,
            eos=[124900],
            vocab_size=128000,
            maximum=256,
            worker_factory=_FakeSession,
            model_id=aliases[0],
            model_aliases=aliases,
            has_vision=True,
            warm_tokens=0,
        )
        cls_api_key = "cls-test-secret"
        cls_server = LFM3AdapterServer(("127.0.0.1", 0), cls_backend, cls_api_key)
        cls_port = cls_server.server_port
        cls_thread = threading.Thread(target=cls_server.serve_forever, daemon=True)
        cls_thread.start()

        def http_req(method, path, body=None, auth=cls_api_key, extra_headers=None):
            conn = http.client.HTTPConnection("127.0.0.1", cls_port, timeout=10)
            try:
                headers = {}
                if auth is not None:
                    headers["Authorization"] = f"Bearer {auth}"
                if extra_headers:
                    headers.update(extra_headers)
                if body is not None:
                    raw = body if isinstance(body, (bytes, bytearray)) else json.dumps(body).encode("utf-8")
                    headers.setdefault("Content-Type", "application/json")
                    conn.request(method, path, body=raw, headers=headers)
                else:
                    conn.request(method, path, headers=headers)
                resp = conn.getresponse()
                data = resp.read()
                return resp.status, dict(resp.getheaders()), data
            finally:
                conn.close()

        ctx_file_path = None
        diff_file_path = None
        try:
            with tempfile.NamedTemporaryFile(mode="wb", suffix=".txt", delete=False) as tf_ctx:
                tf_ctx.write(b"file context payload for cls ingest")
                ctx_file_path = tf_ctx.name
            with tempfile.NamedTemporaryFile(mode="wb", suffix=".diff", delete=False) as tf_diff:
                tf_diff.write(b"+++ b/foo.py\n+print('hi')\n")
                diff_file_path = tf_diff.name

            # GET /health includes `"cls": True`.
            st, _, raw = http_req("GET", "/health", auth=None)
            assert st == 200
            health = json.loads(raw)
            assert health["cls"] is True and health["status"] == "listening"

            # Auth 401 and unknown /v1/cls/* 404.
            st, _, _ = http_req("POST", "/v1/cls/ingest", {"session": "s1", "context": "abc"}, auth=None)
            assert st == 401
            st, _, _ = http_req("POST", "/v1/cls/ingest", {"session": "s1", "context": "abc"}, auth="wrong")
            assert st == 401
            st, _, _ = http_req("POST", "/v1/cls/unknown", {"session": "s1"})
            assert st == 404
            st, _, _ = http_req("POST", "/v1/not-a-route", {"a": 1})
            assert st == 404

            # Strict JSON constant rejection (NaN) and Transfer-Encoding rejection on /v1/cls/ingest.
            st, _, _ = http_req("POST", "/v1/cls/ingest", b'{"session":"s1","context":"x","hippo_tokens":NaN}')
            assert st == 400
            st, _, _ = http_req(
                "POST",
                "/v1/cls/ingest",
                b'{"session":"s1","context":"x"}',
                extra_headers={"Transfer-Encoding": "chunked"},
            )
            assert st == 400

            # Invalid /v1/cls/ingest bodies -> 400 without touching worker.
            for bad_ing in (
                [],
                {},
                {"session": "", "context": "x"},
                {"session": 123, "context": "x"},
                {"session": "s1"},  # neither context nor context_file
                {"session": "s1", "context": "x", "context_file": ctx_file_path},  # both
                {"session": "s1", "context": 42},
                {"session": "s1", "context_file": ""},
                {"session": "s1", "context": "x", "unknown_field": 1},
                {"session": "s1", "context": "x", "hippo_tokens": 0},
                {"session": "s1", "context": "x", "hippo_tokens": True},
                {"session": "s1", "context": "x", "hippo_tokens": 128.5},
                {"session": "s1", "context": "x", "salience": "bogus"},
                {"session": "s1", "context": "x", "repo": ""},
                {"session": "s1", "context": "x", "save_path": ""},
                {"session": "s1", "context": "x", "tokenizer_path": ""},
            ):
                st, _, _ = http_req("POST", "/v1/cls/ingest", bad_ing)
                assert st == 400, f"expected 400 for ingest {bad_ing!r}, got {st}"
            assert cls_backend.worker is None and cls_backend.failures == 0

            # Pre-seed a non-CLS turn so cached_ids is populated, then verify ingest invalidates it.
            cls_backend.worker = _FakeSession(cmd)
            cls_backend.worker.script.append((tok.encode("baseline") + [124900], True, None))
            st, _, raw = http_req(
                "POST",
                "/v1/chat/completions",
                {"model": "lfm3", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
            )
            assert st == 200
            base_res = json.loads(raw)
            assert "cls" not in base_res
            assert len(cls_backend.cached_ids) > 0 and cls_backend.needs_reset is False

            # POST /v1/cls/ingest (inline UTF-8 context) -> 200, temp file cleaned up, prefix cache invalidated.
            st, _, raw = http_req(
                "POST",
                "/v1/cls/ingest",
                {
                    "session": "s1",
                    "repo": "repo-a",
                    "context": "inline UTF-8 context \U0001f680",
                    "hippo_tokens": 256,
                    "salience": "hybrid",
                    "save_path": "/tmp/fake_s1.ncls",
                    "tokenizer_path": "/tmp/fake_tok.json",
                },
            )
            assert st == 200
            ing_res = json.loads(raw)
            assert ing_res["cls_event"] == "ingested" and ing_res["cls_session"] == "s1"
            assert ing_res["cls_repo"] == "repo-a" and ing_res["hippo_tokens"] == 256
            assert ing_res["saved_bytes"] == 2048
            obs_cmd, obs_path, obs_bytes = cls_backend.worker.cls_observed_files[-1]
            assert obs_cmd == "ingest" and obs_bytes == "inline UTF-8 context \U0001f680".encode("utf-8")
            assert not Path(obs_path).exists(), "inline ingest temp file was not unlinked"
            assert cls_backend.cached_ids == [] and cls_backend.cached_images == [] and cls_backend.needs_reset is True
            sent_ing = cls_backend.worker.requests[-1]
            assert sent_ing["cls_cmd"] == "ingest" and sent_ing["cls_hippo_tokens"] == 256
            assert sent_ing["cls_salience"] == "hybrid" and sent_ing["cls_tokenizer_path"] == "/tmp/fake_tok.json"

            # POST /v1/cls/ingest (context_file) -> 200 and preserves original file.
            st, _, raw = http_req(
                "POST",
                "/v1/cls/ingest",
                {"session": "s2", "context_file": ctx_file_path},
            )
            assert st == 200
            ing2 = json.loads(raw)
            assert ing2["cls_session"] == "s2" and ing2["cls_repo"] == "s2"
            assert Path(ctx_file_path).exists()

            # Inline temp file cleanup holds even if worker fails during ingest.
            pre_tmp_names = set(os.listdir(tempfile.gettempdir()))
            cls_backend.worker.cls_fail_next = ProtocolError("simulated ingest failure")
            st, _, _ = http_req(
                "POST",
                "/v1/cls/ingest",
                {"session": "s_fail", "context": "should unlink on error"},
            )
            assert st == 502 and cls_backend.worker is None and cls_backend.failures == 1
            post_tmp_names = set(os.listdir(tempfile.gettempdir()))
            leaked = [n for n in (post_tmp_names - pre_tmp_names) if n.startswith("lfm3-cls-ctx-")]
            assert not leaked, f"leaked inline ingest temp file(s): {leaked}"
            # Reset backend worker & failure counter for remaining tests.
            cls_backend.failures = 0
            cls_backend.worker = _FakeSession(cmd)
            st, _, _ = http_req(
                "POST",
                "/v1/cls/ingest",
                {"session": "s1", "repo": "repo-a", "context": "re-ingested", "hippo_tokens": 256},
            )
            assert st == 200

            # POST /v1/cls/load -> 200 (with & without repo) and invalid args -> 400.
            st, _, raw = http_req(
                "POST",
                "/v1/cls/load",
                {"session": "s3", "load_path": "/tmp/s3.ncls"},
            )
            assert st == 200 and json.loads(raw)["cls_event"] == "loaded"
            assert "cls_repo" not in cls_backend.worker.requests[-1]
            st, _, raw = http_req(
                "POST",
                "/v1/cls/load",
                {"session": "s3", "load_path": "/tmp/s3.ncls", "repo": "repo-c"},
            )
            assert st == 200 and cls_backend.worker.requests[-1]["cls_repo"] == "repo-c"
            for bad_load in (
                {"session": "s3"},
                {"load_path": "/a"},
                {"session": "s3", "load_path": "/a", "extra": 1},
                {"session": "s3", "load_path": 123},
            ):
                st, _, _ = http_req("POST", "/v1/cls/load", bad_load)
                assert st == 400

            # POST /v1/cls/diff (inline + file + cleanup + invalid args 400).
            cls_backend.cached_ids = [1, 2, 3]
            cls_backend.needs_reset = False
            st, _, raw = http_req(
                "POST",
                "/v1/cls/diff",
                {"session": "s1", "repo": "repo-a", "diff": "+added line\n", "save_path": "/tmp/s1_v2.ncls"},
            )
            assert st == 200
            diff_res = json.loads(raw)
            assert diff_res["cls_event"] == "diff_applied" and diff_res["generation"] == 2
            obs_cmd, obs_path, obs_bytes = cls_backend.worker.cls_observed_files[-1]
            assert obs_cmd == "diff" and obs_bytes == b"+added line\n"
            assert not Path(obs_path).exists(), "inline diff temp file was not unlinked"
            assert cls_backend.cached_ids == [] and cls_backend.needs_reset is True

            st, _, raw = http_req(
                "POST",
                "/v1/cls/diff",
                {"session": "s1", "diff_file": diff_file_path},
            )
            assert st == 200 and Path(diff_file_path).exists()
            for bad_diff in (
                {"session": "s1"},
                {"session": "s1", "diff": "x", "diff_file": diff_file_path},
                {"session": "s1", "diff": "x", "bad": True},
                {"session": "s1", "diff": 99},
            ):
                st, _, _ = http_req("POST", "/v1/cls/diff", bad_diff)
                assert st == 400

            # POST /v1/cls/rollback -> 200 and invalid non-empty body -> 400.
            cls_backend.cached_ids = [4, 5, 6]
            cls_backend.needs_reset = False
            st, _, raw = http_req("POST", "/v1/cls/rollback", {})
            assert st == 200 and json.loads(raw)["cls_event"] == "rolled_back"
            assert cls_backend.cached_ids == [] and cls_backend.needs_reset is True
            st, _, _ = http_req("POST", "/v1/cls/rollback", {"unexpected": 1})
            assert st == 400

            # POST /v1/chat/completions with top-level cls_session + DRY + loop_breaker_repeats (warm hit).
            cls_worker_ref = cls_backend.worker
            cls_backend.worker.script.append((tok.encode("clause answer") + [124900], True, None))
            st, _, raw = http_req(
                "POST",
                "/v1/chat/completions",
                {
                    "model": "lfm3",
                    "max_tokens": 32,
                    "cls_session": "s1",
                    "cls_repo": "repo-a",
                    "cls_query_symbols": ["Clause 33.4"],
                    "dry_multiplier": 0.8,
                    "dry_sequence_breakers": ["\n", ":"],
                    "loop_breaker_repeats": 4,
                    "messages": [{"role": "user", "content": "What does Clause 33.4 say?"}],
                },
            )
            assert st == 200
            cls_chat = json.loads(raw)
            assert cls_chat["choices"][0]["message"]["content"] == "clause answer"
            assert cls_chat["cls"]["route"] == "cls_warm" and cls_chat["cls"]["hippo_pos"] == 256
            assert cls_chat["nanoattention"]["cache_source"] == "cls"
            sent_q = cls_backend.worker.requests[-1]
            assert sent_q["cls_cmd"] == "query" and sent_q["cls_session"] == "s1"
            assert sent_q["cls_repo"] == "repo-a" and sent_q["cls_strict"] is True
            assert sent_q["cls_query_symbols"] == ["Clause 33.4"]
            assert sent_q["dry_multiplier"] == 0.8 and sent_q["loop_breaker_repeats"] == 4
            assert cls_backend.cached_ids == [] and cls_backend.needs_reset is True

            # POST /v1/chat/completions with extra_body CLS options & cls_strict=False (escalated flag, still 200).
            cls_backend.worker.cls_route_script.append(
                dict(route="cls_warm", escalated=True, spill_status="spill", spill_reason="bloom_hit", hippo_pos=256)
            )
            cls_backend.worker.script.append((tok.encode("raw cls") + [124900], True, None))
            st, _, raw = http_req(
                "POST",
                "/v1/chat/completions",
                {
                    "model": "lfm3",
                    "max_tokens": 32,
                    "extra_body": {
                        "cls_session": "s1",
                        "cls_strict": False,
                        "cls_query_symbols": ["SYM-1"],
                    },
                    "messages": [{"role": "user", "content": "check SYM-1"}],
                },
            )
            assert st == 200
            ns_chat = json.loads(raw)
            assert ns_chat["choices"][0]["message"]["content"] == "raw cls"
            assert ns_chat["cls"]["route"] == "cls_warm" and ns_chat["cls"]["escalated"] is True
            assert cls_backend.worker.requests[-1]["cls_strict"] is False

            # POST /v1/chat/completions sync with cls_strict=True escalation -> HTTP 409 `cls_spill_escalated`, worker alive!
            cls_backend.worker.cls_route_script.append(
                dict(route="escalate_ol", escalated=True, spill_status="spill", spill_reason="bloom_hit")
            )
            st, _, raw = http_req(
                "POST",
                "/v1/chat/completions",
                {
                    "model": "lfm3",
                    "max_tokens": 32,
                    "cls_session": "s1",
                    "cls_strict": True,
                    "messages": [{"role": "user", "content": "evicted symbol"}],
                },
            )
            assert st == 409
            esc_body = json.loads(raw)
            assert esc_body["error"]["type"] == "cls_spill_escalated"
            assert esc_body["error"]["cls"]["route"] == "escalate_ol"
            assert cls_backend.worker is cls_worker_ref, "strict escalation must NOT kill persistent worker"
            assert cls_backend.failures == 0
            assert cls_backend.cached_ids == [] and cls_backend.needs_reset is True

            # POST /v1/chat/completions streaming CLS warm hit -> SSE chunks + usage with `cls` + `[DONE]`.
            cls_backend.worker.script.append((tok.encode("stream warm") + [124900], True, None))
            st, hdrs, raw = http_req(
                "POST",
                "/v1/chat/completions",
                {
                    "model": "lfm3",
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "max_tokens": 32,
                    "extra_body": {"cls_session": "s1"},
                    "messages": [{"role": "user", "content": "stream it"}],
                },
            )
            assert st == 200 and "text/event-stream" in hdrs.get("Content-Type", "")
            sse_frames = [ln[6:] for ln in raw.decode("utf-8").splitlines() if ln.startswith("data: ")]
            assert sse_frames[-1] == "[DONE]"
            sse_objs = [json.loads(f) for f in sse_frames[:-1]]
            assert sse_objs[0]["choices"][0]["delta"].get("role") == "assistant"
            streamed_text = "".join(
                c["choices"][0]["delta"].get("content", "")
                for c in sse_objs
                if c.get("choices")
            )
            assert streamed_text == "stream warm"
            assert sse_objs[-1].get("cls", {}).get("route") == "cls_warm"
            assert cls_backend.cached_ids == [] and cls_backend.needs_reset is True

            # POST /v1/chat/completions streaming CLS strict escalation -> SSE error event `cls_spill_escalated` + `[DONE]`, worker alive!
            cls_backend.worker.cls_route_script.append(
                dict(route="escalate_ol", escalated=True, spill_status="spill", spill_reason="bloom_hit")
            )
            st, hdrs, raw = http_req(
                "POST",
                "/v1/chat/completions",
                {
                    "model": "lfm3",
                    "stream": True,
                    "max_tokens": 32,
                    "cls_session": "s1",
                    "messages": [{"role": "user", "content": "stream spill"}],
                },
            )
            assert st == 200 and "text/event-stream" in hdrs.get("Content-Type", "")
            esc_frames = [ln[6:] for ln in raw.decode("utf-8").splitlines() if ln.startswith("data: ")]
            assert esc_frames[-1] == "[DONE]"
            esc_objs = [json.loads(f) for f in esc_frames[:-1]]
            assert len(esc_objs) == 1 and esc_objs[0]["error"]["type"] == "cls_spill_escalated"
            assert esc_objs[0]["error"]["cls"]["route"] == "escalate_ol"
            assert cls_backend.worker is cls_worker_ref and cls_backend.failures == 0
            assert cls_backend.cached_ids == [] and cls_backend.needs_reset is True

            # Subsequent non-CLS request sends `reset: True` cleanly and omits `cls`.
            cls_backend.worker.script.append((tok.encode("back to normal") + [124900], True, None))
            st, _, raw = http_req(
                "POST",
                "/v1/chat/completions",
                {"model": "lfm3", "max_tokens": 16, "messages": [{"role": "user", "content": "normal turn"}]},
            )
            assert st == 200
            norm_res = json.loads(raw)
            assert norm_res["choices"][0]["message"]["content"] == "back to normal"
            assert "cls" not in norm_res
            assert cls_backend.worker.requests[-1]["reset"] is True
            assert "cls_cmd" not in cls_backend.worker.requests[-1]

            # Images rejected on CLS query (400).
            st, _, raw = http_req(
                "POST",
                "/v1/chat/completions",
                {
                    "model": "lfm3-vl-2b",
                    "cls_session": "s1",
                    "max_tokens": 16,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": data_uri}},
                                {"type": "text", "text": "describe"},
                            ],
                        }
                    ],
                },
            )
            assert st == 400 and "image" in json.loads(raw)["error"]["message"].lower()

            # Stray CLS fields without cls_session & bad CLS types rejected (400).
            for bad_cls_chat in (
                {"model": "lfm3", "cls_strict": True, "messages": [{"role": "user", "content": "hi"}]},
                {"model": "lfm3", "cls_repo": "r1", "messages": [{"role": "user", "content": "hi"}]},
                {"model": "lfm3", "cls_query_symbols": ["x"], "messages": [{"role": "user", "content": "hi"}]},
                {"model": "lfm3", "extra_body": {"cls_strict": False}, "messages": [{"role": "user", "content": "hi"}]},
                {"model": "lfm3", "cls_session": "", "messages": [{"role": "user", "content": "hi"}]},
                {"model": "lfm3", "cls_session": 123, "messages": [{"role": "user", "content": "hi"}]},
                {"model": "lfm3", "cls_session": "s1", "cls_strict": "yes", "messages": [{"role": "user", "content": "hi"}]},
                {"model": "lfm3", "cls_session": "s1", "cls_strict": 1, "messages": [{"role": "user", "content": "hi"}]},
                {"model": "lfm3", "cls_session": "s1", "cls_repo": "", "messages": [{"role": "user", "content": "hi"}]},
                {"model": "lfm3", "cls_session": "s1", "cls_query_symbols": "foo", "messages": [{"role": "user", "content": "hi"}]},
                {"model": "lfm3", "cls_session": "s1", "cls_query_symbols": [""], "messages": [{"role": "user", "content": "hi"}]},
                {"model": "lfm3", "cls_session": "s1", "cls_query_symbols": [123], "messages": [{"role": "user", "content": "hi"}]},
            ):
                st, _, _ = http_req("POST", "/v1/chat/completions", bad_cls_chat)
                assert st == 400, f"expected 400 for CLS chat {bad_cls_chat!r}, got {st}"

            # Omitted max_tokens clamps cleanly against context - hippo_tokens - len(ids),
            # and exceeding context with hippo_tokens fails with 400 before touching the worker.
            cls_backend.cls_hippo_tokens["s_huge"] = cls_backend.context - 64
            huge_plan = cls_backend.prepare(
                {"model": "lfm3", "cls_session": "s_huge", "messages": [{"role": "user", "content": "hi"}]}
            )
            assert huge_plan["budget"] == cls_backend.context - cls_backend.cls_hippo_tokens["s_huge"] - len(huge_plan["ids"])
            assert huge_plan["budget"] > 0
            cls_backend.cls_hippo_tokens["s_full"] = cls_backend.context - 1
            st_full, _, raw_full = http_req(
                "POST",
                "/v1/chat/completions",
                {"model": "lfm3", "cls_session": "s_full", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert st_full == 400 and b"context_length_exceeded" in raw_full
            cls_backend.cls_hippo_tokens.pop("s_huge", None)
            cls_backend.cls_hippo_tokens.pop("s_full", None)
        finally:
            cls_backend.close()
            cls_server.shutdown()
            cls_server.server_close()
            cls_thread.join(timeout=5)
            for p in (ctx_file_path, diff_file_path):
                if p is not None:
                    try:
                        os.unlink(p)
                    except OSError:
                        pass
    finally:
        try:
            os.unlink(local_img)
        except OSError:
            pass

    print(
        "SELF-TEST PASS: tokenizer, chat template, <think>/<tool_call> (sync+stream), "
        "multimodal extraction/fingerprint, stop sequences, SSE framing, prefix reuse, "
        "DRY sampling, loop breaker, CLS O(1) KV cache"
    )
    return 0


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", type=Path, help="LFM3 or LFM3-VL checkpoint directory")
    ap.add_argument("--draft", type=Path, default=None, help="Tree-DFlash2 draft directory")
    ap.add_argument(
        "--tree-nodes",
        type=int,
        default=DEFAULT_TREE_NODES,
        help=f"tree draft nodes 1..31 (default: {DEFAULT_TREE_NODES})",
    )
    ap.add_argument(
        "--knobs",
        default=DEFAULT_KNOBS,
        help=f"nano knob preset or JSON file (default: {DEFAULT_KNOBS})",
    )
    ap.add_argument(
        "--context",
        type=int,
        default=DEFAULT_CONTEXT,
        help=f"context length (default: {DEFAULT_CONTEXT})",
    )
    ap.add_argument(
        "--binary",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "zig-out/bin/nano",
        help="path to nano binary (default: ./zig-out/bin/nano)",
    )
    ap.add_argument("--host", default="127.0.0.1", help="bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8080, help="bind port (default: 8080)")
    ap.add_argument(
        "--model-id",
        default=None,
        help="primary served model id (default: checkpoint directory basename)",
    )
    think_group = ap.add_mutually_exclusive_group()
    think_group.add_argument(
        "--enable-thinking",
        dest="enable_thinking",
        action="store_true",
        help="default to thinking mode (<think>)",
    )
    think_group.add_argument(
        "--no-thinking",
        dest="enable_thinking",
        action="store_false",
        help="default to non-thinking mode (<think></think>, default)",
    )
    ap.set_defaults(enable_thinking=False)
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="default max completion tokens (default: min(4096, context - 1))",
    )
    ap.add_argument(
        "--max-image-tokens",
        type=int,
        default=DEFAULT_MAX_IMAGE_TOKENS,
        help=f"max encoded tokens per image (default: {DEFAULT_MAX_IMAGE_TOKENS})",
    )
    ap.add_argument(
        "--allow-local-images",
        action="store_true",
        help="allow local path / file:// image inputs on non-loopback binds",
    )
    ap.add_argument(
        "--allow-remote-images",
        action="store_true",
        help="allow http(s):// image URLs on non-loopback binds",
    )
    ap.add_argument("--timeout", type=float, default=900.0, help="native exchange timeout seconds")
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="run pure CPU offline unit tests (no GPU / no nano subprocess)",
    )
    args = ap.parse_args()

    if args.self_test:
        raise SystemExit(self_test())
    if args.model is None:
        ap.error("--model CHECKPOINT is required unless --self-test is passed")
    if not (1 <= args.tree_nodes <= 31):
        ap.error("--tree-nodes must be in 1..31")
    if not (0 <= args.port <= 65535):
        ap.error("--port must be in 0..65535")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        ap.error("--timeout must be finite and > 0")
    if not (1 <= args.max_image_tokens <= 4096):
        ap.error("--max-image-tokens must be in 1..4096")

    loopback = is_loopback_host(args.host)
    try:
        api_key = resolve_api_key(args.host)
    except ValueError as exc:
        ap.error(str(exc))
    allow_local_images = loopback or bool(args.allow_local_images)
    allow_remote_images = loopback or bool(args.allow_remote_images)

    ckpt = args.model.resolve()
    meta = checkpoint_meta(ckpt)
    if not (0 < args.context <= meta["max_ctx"]):
        ap.error(f"--context must be in 1..{meta['max_ctx']}")
    default_max_tokens = args.max_tokens if args.max_tokens is not None else min(4096, max(1, args.context - 1))
    if not (0 < default_max_tokens < args.context):
        ap.error(f"--max-tokens must be in 1..{args.context - 1}")

    aliases = derive_model_aliases(ckpt, args.model_id, has_vision=meta["has_vision"])
    tokenizer = LFM3Tokenizer.from_file(ckpt / "tokenizer.json")
    cmd = native_command(
        args.binary.resolve(),
        ckpt,
        args.context,
        knobs=args.knobs,
        draft=args.draft.resolve() if args.draft is not None else None,
        tree_nodes=args.tree_nodes,
    )
    backend = LFM3Backend(
        tokenizer,
        cmd,
        context=args.context,
        eos=meta["eos"],
        vocab_size=meta["vocab_size"],
        maximum=default_max_tokens,
        timeout=args.timeout,
        model_id=aliases[0],
        model_aliases=aliases,
        default_enable_thinking=args.enable_thinking,
        has_vision=meta["has_vision"],
        image_token_id=meta["image_token_id"],
        max_image_tokens=args.max_image_tokens,
        warm_tokens=_default_warm_tokens(args.context),
        allow_local_images=allow_local_images,
        allow_remote_images=allow_remote_images,
    )
    server = LFM3AdapterServer((args.host, args.port), backend, api_key)
    stopped = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *unused: stopped.set())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(
        json.dumps(
            dict(
                event="ready",
                streaming=True,
                host=args.host,
                port=server.server_port,
                model=aliases[0],
                aliases=list(aliases),
                tokenizer=tokenizer.kind,
                vision=meta["has_vision"],
                image_token_id=meta["image_token_id"] if meta["has_vision"] else None,
                draft=str(args.draft.resolve()) if args.draft is not None else None,
                tree=args.draft is not None,
                tree_nodes=args.tree_nodes if args.draft is not None else None,
                knobs=args.knobs,
                enable_thinking=args.enable_thinking,
                context_length=args.context,
            )
        ),
        flush=True,
    )
    try:
        stopped.wait()
    finally:
        backend.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


if __name__ == "__main__":
    main()
