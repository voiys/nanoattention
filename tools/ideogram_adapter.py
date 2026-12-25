#!/usr/bin/env python3
"""OpenAI-compatible Images HTTP adapter driving `nano-ideogram serve` over NDJSON pipes.

Pure Python 3 stdlib only (zero sibling or third-party imports).
Routes:
- GET  /health                  (unauthenticated)
- GET  /v1/models               (Bearer auth)
- POST /v1/images/generations   (Bearer auth, JSON)
- POST /v1/images/edits         (Bearer auth, multipart/form-data or JSON)
"""
import argparse
import base64
import binascii
import copy
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import secrets
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
from urllib.parse import urlsplit
import urllib.request
import uuid

MAX_BODY = 64 * 1024 * 1024
MAX_IMAGE_BYTES = 48 * 1024 * 1024
MAX_WORKER_REQ_LINE_BYTES = 128 * 1024 * 1024
MAX_WORKER_RESP_LINE_BYTES = 256 * 1024 * 1024
MAX_MULTIPART_PARTS = 64
MAX_MULTIPART_HEADER_BYTES = 16384
MAX_IMAGES_PER_REQUEST = 4
MIN_DIM = 256
MAX_DIM = 8192
MAX_PIXELS = 4096 * 4096
DIM_MULTIPLE = 16
MIN_STEPS = 1
MAX_STEPS = 100
MAX_SEED = (1 << 64) - 1
DEFAULT_SIZE = "1024x1024"
DEFAULT_STEPS = 12
DEFAULT_TEACACHE = 0.0
DEFAULT_STRENGTH = 1.0
DEFAULT_READY_TIMEOUT = 120.0
DEFAULT_REQUEST_TIMEOUT = 300.0
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8082
DEFAULT_MODEL_ID = "ideogram-4.6-dev"
STDERR_RING_BYTES = 16384
ALLOWED_DATA_URI_MIMES = frozenset({"image/png", "image/jpeg", "image/jpg", "image/webp"})
_ASCII_WHITESPACE_TABLE = str.maketrans("", "", " \t\r\n\f\v")
_CLIENT_ERROR_TOKENS = (
    "BadRequest",
    "Invalid",
    "Missing",
    "Empty",
    "Unsupported",
    "Unknown",
    "ImageLoadFailed",
    "TooMany",
    "Incomplete",
    "SizeNotAligned",
    "SequenceTooLong",
    "TooLarge",
)


class AdapterError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = int(status)


class _WorkerDeadError(Exception):
    pass


class _WorkerTimeoutError(Exception):
    pass


def is_loopback_host(host):
    return isinstance(host, str) and host.strip().lower() in ("127.0.0.1", "::1", "localhost")


def resolve_api_key(host, env=None):
    source = os.environ if env is None else env
    if is_loopback_host(host):
        return source.get("NANOATTENTION_API_KEY", "").strip() or "local"
    key = source.get("NANOATTENTION_API_KEY", "").strip()
    if not key or key == "local":
        raise ValueError(
            "non-loopback bind requires NANOATTENTION_API_KEY to be explicitly set "
            "to a non-empty value != 'local'"
        )
    return key


def derive_model_aliases(checkpoint, model_id=None):
    ckpt_name = Path(checkpoint).name if checkpoint else ""
    candidates = []
    if model_id and model_id.strip():
        candidates.append(model_id.strip())
    if ckpt_name:
        candidates.append(ckpt_name)
    candidates.extend((DEFAULT_MODEL_ID, "ideogram"))
    out = []
    seen = set()
    for name in candidates:
        low = name.lower()
        if low not in seen:
            seen.add(low)
            out.append(name)
    return tuple(out)


def build_native_command(
    binary,
    model,
    *,
    unpack_fp8=None,
    min_image_side=None,
):
    cmd = [str(binary), "serve", "--model", str(model)]
    if unpack_fp8 is True:
        cmd.append("--unpack-fp8")
    elif unpack_fp8 is False:
        cmd.append("--no-unpack-fp8")
    if min_image_side is not None:
        if type(min_image_side) is not int or min_image_side <= 0:
            raise ValueError("min_image_side must be a positive integer")
        cmd += ["--min-image-side", str(min_image_side)]
    return cmd


def _is_strict_int(value):
    return type(value) is int


def _is_strict_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def parse_size(raw, field="size", *, min_dim=MIN_DIM):
    if not isinstance(raw, str):
        raise AdapterError(f"{field} must be a 'WxH' string", 400)
    text = raw.strip()
    sep_idx = text.find("x")
    if sep_idx < 0:
        sep_idx = text.find("X")
    if sep_idx <= 0 or sep_idx >= len(text) - 1:
        raise AdapterError(f"{field} must be formatted as 'WxH'", 400)
    w_str = text[:sep_idx]
    h_str = text[sep_idx + 1 :]
    if not (w_str.isascii() and w_str.isdigit() and h_str.isascii() and h_str.isdigit()):
        raise AdapterError(f"{field} must contain positive integer dimensions", 400)
    w = int(w_str)
    h = int(h_str)
    if not (min_dim <= w <= MAX_DIM and min_dim <= h <= MAX_DIM):
        raise AdapterError(
            f"{field} dimensions must be in {min_dim}..{MAX_DIM} (got {w}x{h})", 400
        )
    if w % DIM_MULTIPLE != 0 or h % DIM_MULTIPLE != 0:
        raise AdapterError(
            f"{field} dimensions must be multiples of {DIM_MULTIPLE} (got {w}x{h})", 400
        )
    if w * h > MAX_PIXELS:
        raise AdapterError(
            f"{field} pixel count {w * h} exceeds limit {MAX_PIXELS} ({w}x{h})", 400
        )
    return w, h


def _decode_base64_bytes(raw_b64, field="image"):
    if not isinstance(raw_b64, str):
        raise AdapterError(f"{field} base64 payload must be a string", 400)
    compact = raw_b64.translate(_ASCII_WHITESPACE_TABLE)
    if not compact:
        raise AdapterError(f"{field} base64 payload must not be empty", 400)
    if (len(compact) // 4) * 3 > MAX_IMAGE_BYTES + 3:
        raise AdapterError(f"{field} exceeds size limit", 400)
    try:
        data = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError):
        raise AdapterError(f"invalid base64 data for {field}", 400)
    if not data:
        raise AdapterError(f"decoded {field} is empty", 400)
    if len(data) > MAX_IMAGE_BYTES:
        raise AdapterError(f"{field} exceeds size limit", 400)
    return data


def _normalize_image_b64(raw_value, field="image"):
    if not isinstance(raw_value, str):
        raise AdapterError(f"{field} must be a base64 string or image data URI", 400)
    text = raw_value.strip()
    if not text:
        raise AdapterError(f"{field} must not be empty", 400)
    if text.startswith("data:"):
        comma = text.find(",")
        if comma < 0:
            raise AdapterError(f"invalid data URI for {field}", 400)
        header = text[:comma]
        b64_part = text[comma + 1 :]
        if not header.endswith(";base64"):
            raise AdapterError(f"{field} data URI must be base64-encoded", 400)
        mime = header[5:-7].strip().lower()
        if mime not in ALLOWED_DATA_URI_MIMES:
            raise AdapterError(f"unsupported image MIME type for {field}: {mime!r}", 400)
        raw_bytes = _decode_base64_bytes(b64_part, field=field)
    elif "://" in text[:16]:
        raise AdapterError(f"{field} URLs are not supported; supply base64 or data: URI", 400)
    else:
        raw_bytes = _decode_base64_bytes(text, field=field)
    return base64.b64encode(raw_bytes).decode("ascii")


def _encode_uploaded_image(data, field="image"):
    if not data:
        raise AdapterError(f"uploaded {field} file must not be empty", 400)
    if len(data) > MAX_IMAGE_BYTES:
        raise AdapterError(f"uploaded {field} exceeds size limit", 400)
    return base64.b64encode(data).decode("ascii")


def _split_header_params(header_value):
    parts = []
    buf = []
    in_quotes = False
    escaped = False
    for ch in header_value:
        if escaped:
            buf.append(ch)
            escaped = False
        elif in_quotes and ch == "\\":
            buf.append(ch)
            escaped = True
        elif ch == '"':
            in_quotes = not in_quotes
            buf.append(ch)
        elif ch == ";" and not in_quotes:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    if in_quotes:
        raise AdapterError("unterminated quoted string in header", 400)
    parts.append("".join(buf))
    return parts


def _unquote_param(val):
    s = val.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        inner = s[1:-1]
        out = []
        i = 0
        while i < len(inner):
            ch = inner[i]
            if ch == "\\" and i + 1 < len(inner):
                out.append(inner[i + 1])
                i += 2
            else:
                out.append(ch)
                i += 1
        return "".join(out)
    return s


def parse_header_value(header_value):
    if not isinstance(header_value, str):
        raise AdapterError("missing header value", 400)
    segments = _split_header_params(header_value)
    main = segments[0].strip().lower()
    params = {}
    for seg in segments[1:]:
        seg = seg.strip()
        if not seg:
            continue
        eq = seg.find("=")
        if eq <= 0:
            raise AdapterError("malformed header parameter", 400)
        key = seg[:eq].strip().lower()
        val = _unquote_param(seg[eq + 1 :])
        params[key] = val
    return main, params


def _find_boundary_marker(body, delim, start):
    """Find next `\\r\\n--<boundary>` followed by `--` or optional OWS + (`\\r\\n` | EOF)."""
    needle = b"\r\n" + delim
    body_len = len(body)
    needle_len = len(needle)
    pos = start
    while True:
        idx = body.find(needle, pos)
        if idx < 0:
            return -1, False, -1
        after = idx + needle_len
        if after + 2 <= body_len and body[after : after + 2] == b"--":
            end = after + 2
            while end < body_len and body[end] in (0x20, 0x09):
                end += 1
            if end == body_len or body[end : end + 2] == b"\r\n":
                return idx, True, end
        else:
            end = after
            while end < body_len and body[end] in (0x20, 0x09):
                end += 1
            if end + 2 <= body_len and body[end : end + 2] == b"\r\n":
                return idx, False, end + 2
        pos = idx + 2


def parse_multipart_form_data(content_type, body):
    """Pure-stdlib RFC 7578/2046 multipart/form-data parser (no deprecated cgi module).

    Returns (fields, files):
    - fields: dict[str, list[str]]
    - files: list[tuple[str, str, str | None, bytes]] preserving arrival order:
      (field_name, filename, content_type, raw_bytes)
    """
    media_type, params = parse_header_value(content_type)
    if media_type != "multipart/form-data":
        raise AdapterError("expected multipart/form-data Content-Type", 400)
    boundary = params.get("boundary")
    if not boundary:
        raise AdapterError("multipart Content-Type missing boundary parameter", 400)
    if len(boundary) > 200 or "\r" in boundary or "\n" in boundary:
        raise AdapterError("invalid multipart boundary", 400)
    try:
        delim = b"--" + boundary.encode("latin-1")
    except UnicodeEncodeError:
        raise AdapterError("multipart boundary must be latin-1/ASCII", 400)

    body_len = len(body)
    delim_len = len(delim)
    if body.startswith(delim):
        after = delim_len
        if after + 2 <= body_len and body[after : after + 2] == b"--":
            return {}, []
        while after < body_len and body[after] in (0x20, 0x09):
            after += 1
        if body[after : after + 2] != b"\r\n":
            raise AdapterError("malformed opening multipart boundary", 400)
        cursor = after + 2
    else:
        _, is_closing, cursor = _find_boundary_marker(body, delim, 0)
        if cursor < 0:
            raise AdapterError("multipart body missing opening boundary", 400)
        if is_closing:
            return {}, []

    fields = {}
    files = []
    part_count = 0
    while True:
        part_count += 1
        if part_count > MAX_MULTIPART_PARTS:
            raise AdapterError(f"multipart body exceeds {MAX_MULTIPART_PARTS} parts", 400)

        hdr_end = body.find(b"\r\n\r\n", cursor)
        if hdr_end < 0:
            raise AdapterError("multipart part missing header terminator", 400)
        if hdr_end - cursor > MAX_MULTIPART_HEADER_BYTES:
            raise AdapterError("multipart part headers exceed limit", 400)
        raw_headers = body[cursor:hdr_end]
        if not raw_headers:
            raise AdapterError("multipart part missing headers", 400)

        headers = {}
        try:
            header_text = raw_headers.decode("latin-1")
        except UnicodeError:
            raise AdapterError("invalid multipart part headers", 400)
        for line in header_text.split("\r\n"):
            if not line or line[0] in (" ", "\t"):
                raise AdapterError("malformed multipart header line", 400)
            colon = line.find(":")
            if colon <= 0:
                raise AdapterError("malformed multipart header line", 400)
            h_name = line[:colon].strip().lower()
            h_val = line[colon + 1 :].strip()
            headers[h_name] = h_val

        cd_raw = headers.get("content-disposition")
        if not cd_raw:
            raise AdapterError("multipart part missing Content-Disposition", 400)
        disp, cd_params = parse_header_value(cd_raw)
        if disp != "form-data":
            raise AdapterError("multipart part Content-Disposition must be form-data", 400)
        field_name = cd_params.get("name")
        if not field_name:
            raise AdapterError("multipart part missing field name", 400)

        data_start = hdr_end + 4
        data_end, is_closing, next_cursor = _find_boundary_marker(body, delim, data_start)
        if data_end < 0:
            raise AdapterError("multipart body missing closing boundary", 400)
        part_data = body[data_start:data_end]

        is_file = "filename" in cd_params or "filename*" in cd_params
        if is_file:
            filename = cd_params.get("filename", "")
            part_ct = headers.get("content-type")
            files.append((field_name, filename, part_ct, part_data))
        else:
            try:
                text_val = part_data.decode("utf-8")
            except UnicodeDecodeError:
                raise AdapterError(f"multipart field {field_name!r} must be valid UTF-8", 400)
            fields.setdefault(field_name, []).append(text_val)

        if is_closing:
            break
        cursor = next_cursor

    return fields, files


def _parse_model(val):
    if val is None:
        return None
    if not isinstance(val, str) or not val.strip():
        raise AdapterError("model must be a non-empty string", 400)
    return val.strip()


def _parse_prompt(val):
    if not isinstance(val, str) or not val.strip():
        raise AdapterError("prompt must be a non-empty string", 400)
    return val


def _parse_n(val, from_form=False):
    if val is None or (from_form and val == ""):
        return 1
    if from_form:
        try:
            n = int(val.strip())
        except ValueError:
            raise AdapterError("n must be an integer in 1..4", 400)
    else:
        if not _is_strict_int(val):
            raise AdapterError("n must be an integer in 1..4", 400)
        n = val
    if not (1 <= n <= MAX_IMAGES_PER_REQUEST):
        raise AdapterError(f"n must be in 1..{MAX_IMAGES_PER_REQUEST}", 400)
    return n


def _parse_response_format(val, from_form=False):
    if val is None or (from_form and val == ""):
        return "b64_json"
    if not isinstance(val, str):
        raise AdapterError("response_format must be a string", 400)
    rf = val.strip()
    if rf == "url":
        raise AdapterError("response_format 'url' is not supported; use 'b64_json'", 400)
    if rf != "b64_json":
        raise AdapterError(f"unsupported response_format: {rf!r}", 400)
    return rf


def _parse_steps(val, default_steps, field="steps", from_form=False):
    if val is None or (from_form and val == ""):
        return default_steps
    if from_form:
        try:
            steps = int(val.strip())
        except ValueError:
            raise AdapterError(f"{field} must be an integer in {MIN_STEPS}..{MAX_STEPS}", 400)
    else:
        if not _is_strict_int(val):
            raise AdapterError(f"{field} must be an integer in {MIN_STEPS}..{MAX_STEPS}", 400)
        steps = val
    if not (MIN_STEPS <= steps <= MAX_STEPS):
        raise AdapterError(f"{field} must be in {MIN_STEPS}..{MAX_STEPS}", 400)
    return steps


def _parse_seed(val, from_form=False):
    if val is None or (from_form and val.strip() == ""):
        return secrets.randbits(64)
    if from_form:
        try:
            seed = int(val.strip())
        except ValueError:
            raise AdapterError("seed must be an integer in 0..2^64-1", 400)
    else:
        if not _is_strict_int(val):
            raise AdapterError("seed must be an integer in 0..2^64-1", 400)
        seed = val
    if not (0 <= seed <= MAX_SEED):
        raise AdapterError("seed must be in 0..2^64-1", 400)
    return seed


def _parse_teacache(val, default_teacache, from_form=False):
    if val is None or (from_form and val.strip() == ""):
        return float(default_teacache)
    if from_form:
        try:
            tc = float(val.strip())
        except ValueError:
            raise AdapterError("teacache must be a float in 0.0..1.0", 400)
    else:
        if not _is_strict_number(val):
            raise AdapterError("teacache must be a finite number in 0.0..1.0", 400)
        tc = float(val)
    if not math.isfinite(tc) or not (0.0 <= tc <= 1.0):
        raise AdapterError("teacache must be in 0.0..1.0", 400)
    return tc


def _parse_strength(val, field="strength", from_form=False):
    if val is None or (from_form and val.strip() == ""):
        return DEFAULT_STRENGTH
    if from_form:
        try:
            s = float(val.strip())
        except ValueError:
            raise AdapterError(f"{field} must be a float in (0.0, 1.0]", 400)
    else:
        if not _is_strict_number(val):
            raise AdapterError(f"{field} must be a finite number in (0.0, 1.0]", 400)
        s = float(val)
    if not math.isfinite(s) or not (0.0 < s <= 1.0):
        raise AdapterError(f"{field} must be in (0.0, 1.0]", 400)
    return s


def _parse_bool(val, default, field, from_form=False):
    if val is None or (from_form and val.strip() == ""):
        return default
    if from_form:
        low = val.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
        raise AdapterError(f"{field} must be a boolean", 400)
    if type(val) is not bool:
        raise AdapterError(f"{field} must be a boolean", 400)
    return val


def _single_form_field(fields, name):
    vals = fields.get(name)
    if not vals:
        return None
    if len(vals) != 1:
        raise AdapterError(f"duplicate form field: {name!r}", 400)
    return vals[0]


def prepare_generation_request(
    payload,
    *,
    default_steps=DEFAULT_STEPS,
    default_teacache=DEFAULT_TEACACHE,
    min_dim=MIN_DIM,
):
    if not isinstance(payload, dict):
        raise AdapterError("request payload must be a JSON object", 400)
    _parse_model(payload.get("model"))
    prompt = _parse_prompt(payload.get("prompt"))
    n = _parse_n(payload.get("n"))
    _parse_response_format(payload.get("response_format"))
    size_raw = payload.get("size")
    width, height = parse_size(DEFAULT_SIZE if size_raw is None else size_raw, "size", min_dim=min_dim)
    steps = _parse_steps(payload.get("steps"), default_steps)
    seed = _parse_seed(payload.get("seed"))
    teacache = _parse_teacache(payload.get("teacache"), default_teacache)
    strength = _parse_strength(payload.get("strength"))
    snapback = _parse_bool(payload.get("snapback"), False, "snapback")

    req = {
        "id": "gen-" + uuid.uuid4().hex,
        "prompt": prompt,
        "width": width,
        "height": height,
        "steps": steps,
        "seed": seed,
        "num_images": n,
        "teacache": teacache,
        "strength": strength,
        "snapback": snapback,
    }

    init_image = payload.get("init_image")
    if init_image is not None:
        req["init_image_b64"] = _normalize_image_b64(init_image, field="init_image")
    elif strength < 1.0:
        raise AdapterError("strength < 1.0 requires init_image", 400)

    hires_size = payload.get("hires_size")
    if hires_size is not None:
        hw, hh = parse_size(hires_size, "hires_size", min_dim=min_dim)
        req["hires_width"] = hw
        req["hires_height"] = hh

    hires_steps = payload.get("hires_steps")
    if hires_steps is not None:
        req["hires_steps"] = _parse_steps(hires_steps, default_steps, field="hires_steps")

    hires_strength = payload.get("hires_strength")
    if hires_strength is not None:
        req["hires_strength"] = _parse_strength(hires_strength, field="hires_strength")

    return req


def prepare_edit_request_json(
    payload,
    *,
    default_steps=DEFAULT_STEPS,
    default_teacache=DEFAULT_TEACACHE,
    min_dim=MIN_DIM,
):
    if not isinstance(payload, dict):
        raise AdapterError("request payload must be a JSON object", 400)
    _parse_model(payload.get("model"))
    prompt = _parse_prompt(payload.get("prompt"))
    n = _parse_n(payload.get("n"))
    _parse_response_format(payload.get("response_format"))
    steps = _parse_steps(payload.get("steps"), default_steps)
    seed = _parse_seed(payload.get("seed"))
    teacache = _parse_teacache(payload.get("teacache"), default_teacache)
    strength = _parse_strength(payload.get("strength"))
    snapback = _parse_bool(payload.get("snapback"), True, "snapback")

    has_image = payload.get("image") is not None
    has_images = payload.get("images") is not None
    if has_image and has_images:
        raise AdapterError("specify either 'image' or 'images', not both", 400)
    if not has_image and not has_images:
        raise AdapterError("edit request requires 'image' or 'images'", 400)

    ref_images_b64 = []
    if has_image:
        ref_images_b64.append(_normalize_image_b64(payload["image"], field="image"))
    else:
        raw_images = payload["images"]
        if not isinstance(raw_images, list) or not (1 <= len(raw_images) <= MAX_IMAGES_PER_REQUEST):
            raise AdapterError(
                f"images must be an array of 1..{MAX_IMAGES_PER_REQUEST} images", 400
            )
        for idx, item in enumerate(raw_images):
            ref_images_b64.append(_normalize_image_b64(item, field=f"images[{idx}]"))

    req = {
        "id": "edit-" + uuid.uuid4().hex,
        "prompt": prompt,
        "steps": steps,
        "seed": seed,
        "num_images": n,
        "teacache": teacache,
        "strength": strength,
        "snapback": snapback,
        "ref_images_b64": ref_images_b64,
    }

    size_raw = payload.get("size")
    if size_raw is not None:
        width, height = parse_size(size_raw, "size", min_dim=min_dim)
        req["width"] = width
        req["height"] = height

    if strength < 1.0:
        req["init_image_b64"] = ref_images_b64[0]

    mask_raw = payload.get("mask")
    if mask_raw is not None:
        req["mask_b64"] = _normalize_image_b64(mask_raw, field="mask")

    return req


def prepare_edit_request_multipart(
    fields,
    files,
    *,
    default_steps=DEFAULT_STEPS,
    default_teacache=DEFAULT_TEACACHE,
    min_dim=MIN_DIM,
):
    _parse_model(_single_form_field(fields, "model"))
    prompt_raw = _single_form_field(fields, "prompt")
    prompt = _parse_prompt(prompt_raw)
    n = _parse_n(_single_form_field(fields, "n"), from_form=True)
    _parse_response_format(_single_form_field(fields, "response_format"), from_form=True)
    steps = _parse_steps(_single_form_field(fields, "steps"), default_steps, from_form=True)
    seed = _parse_seed(_single_form_field(fields, "seed"), from_form=True)
    teacache = _parse_teacache(_single_form_field(fields, "teacache"), default_teacache, from_form=True)
    strength = _parse_strength(_single_form_field(fields, "strength"), from_form=True)
    snapback = _parse_bool(_single_form_field(fields, "snapback"), True, "snapback", from_form=True)

    ref_images_b64 = []
    mask_b64 = None
    for field_name, _filename, _part_ct, data in files:
        if field_name in ("image", "image[]"):
            if len(ref_images_b64) >= MAX_IMAGES_PER_REQUEST:
                raise AdapterError(
                    f"at most {MAX_IMAGES_PER_REQUEST} reference images are allowed", 400
                )
            ref_images_b64.append(_encode_uploaded_image(data, field=field_name))
        elif field_name == "mask":
            if mask_b64 is not None:
                raise AdapterError("at most one mask file is allowed", 400)
            mask_b64 = _encode_uploaded_image(data, field="mask")
        else:
            raise AdapterError(f"unexpected file field: {field_name!r}", 400)

    if not ref_images_b64:
        raise AdapterError("edit request requires at least one 'image' or 'image[]' file", 400)

    req = {
        "id": "edit-" + uuid.uuid4().hex,
        "prompt": prompt,
        "steps": steps,
        "seed": seed,
        "num_images": n,
        "teacache": teacache,
        "strength": strength,
        "snapback": snapback,
        "ref_images_b64": ref_images_b64,
    }

    size_raw = _single_form_field(fields, "size")
    if size_raw is not None and size_raw.strip() != "":
        width, height = parse_size(size_raw, "size", min_dim=min_dim)
        req["width"] = width
        req["height"] = height

    if strength < 1.0:
        req["init_image_b64"] = ref_images_b64[0]

    if mask_b64 is not None:
        req["mask_b64"] = mask_b64

    return req


def _classify_worker_error(message):
    if any(tok in message for tok in _CLIENT_ERROR_TOKENS):
        return 400
    return 500


class IdeogramSubprocessWorker:
    """Persistent FIFO-serialized worker driving `nano-ideogram serve` over NDJSON pipes."""

    def __init__(
        self,
        command,
        ready_timeout=DEFAULT_READY_TIMEOUT,
        request_timeout=DEFAULT_REQUEST_TIMEOUT,
        popen_factory=None,
    ):
        self.command = list(command)
        self.ready_timeout = float(ready_timeout)
        self.request_timeout = float(request_timeout)
        self._popen_factory = popen_factory

        # Strict FIFO ticket queue around worker I/O.
        self._fifo_cond = threading.Condition()
        self._next_ticket = 0
        self._serving_ticket = 0

        # Lightweight lock solely for /health snapshots & closed flag (never held during I/O).
        self._state_lock = threading.Lock()
        self._proc = None
        self._ready_info = {}
        self._closed = False

        self._buf = bytearray()
        self._stderr_lock = threading.Lock()
        self._stderr_ring = bytearray()
        self._stderr_thread = None
        self.start_count = 0
        self.saw_bye = False

    def _acquire_fifo(self):
        with self._fifo_cond:
            ticket = self._next_ticket
            self._next_ticket += 1
            while self._serving_ticket != ticket:
                self._fifo_cond.wait()

    def _release_fifo(self):
        with self._fifo_cond:
            self._serving_ticket += 1
            self._fifo_cond.notify_all()

    @property
    def alive(self):
        with self._state_lock:
            proc = self._proc
        return proc is not None and proc.poll() is None

    def health_snapshot(self, default_model_id):
        with self._state_lock:
            proc = self._proc
            info = dict(self._ready_info)
        alive = proc is not None and proc.poll() is None
        return {
            "status": "ok",
            "model": default_model_id or info.get("model"),
            "backend": info.get("backend"),
            "unpacked_fp8": info.get("unpacked_fp8"),
            "worker_alive": alive,
        }

    def _drain_stderr(self, stream):
        try:
            fd = stream.fileno()
        except (OSError, ValueError):
            return
        while True:
            try:
                chunk = os.read(fd, 4096)
            except InterruptedError:
                continue
            except OSError:
                break
            if not chunk:
                break
            with self._stderr_lock:
                self._stderr_ring.extend(chunk)
                excess = len(self._stderr_ring) - STDERR_RING_BYTES
                if excess > 0:
                    del self._stderr_ring[:excess]

    def _stderr_tail(self):
        with self._stderr_lock:
            return self._stderr_ring.decode("utf-8", errors="replace").strip()

    def _read_line_locked(self, deadline, max_bytes=MAX_WORKER_RESP_LINE_BYTES):
        proc = self._proc
        if proc is None or proc.stdout is None:
            raise _WorkerDeadError("ideogram worker is not running")
        try:
            fd = proc.stdout.fileno()
        except (OSError, ValueError) as exc:
            raise _WorkerDeadError(f"ideogram worker stdout closed: {exc}") from exc
        while True:
            nl = self._buf.find(b"\n")
            if nl >= 0:
                if nl > max_bytes:
                    raise _WorkerDeadError("ideogram worker response line exceeded limit")
                raw = bytes(self._buf[:nl])
                del self._buf[: nl + 1]
                return raw
            if len(self._buf) > max_bytes:
                raise _WorkerDeadError("ideogram worker response line exceeded limit")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _WorkerTimeoutError("ideogram worker timed out")
            try:
                readable, _, _ = select.select([fd], [], [], remaining)
            except InterruptedError:
                continue
            except (OSError, ValueError) as exc:
                raise _WorkerDeadError(f"ideogram worker select failed: {exc}") from exc
            if not readable:
                raise _WorkerTimeoutError("ideogram worker timed out")
            try:
                chunk = os.read(fd, 65536)
            except InterruptedError:
                continue
            except OSError as exc:
                raise _WorkerDeadError(f"ideogram worker read failed: {exc}") from exc
            if not chunk:
                raise _WorkerDeadError("ideogram worker exited before responding")
            self._buf.extend(chunk)

    def _write_line_locked(self, payload, deadline=None):
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise _WorkerDeadError("ideogram worker is not running")
        data = (json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
        if len(data) > MAX_WORKER_REQ_LINE_BYTES:
            raise AdapterError("worker request line exceeds limit", 413)
        try:
            fd = proc.stdin.fileno()
        except (OSError, ValueError) as exc:
            raise _WorkerDeadError(f"ideogram worker stdin closed: {exc}") from exc
        if deadline is None:
            deadline = time.monotonic() + self.request_timeout
        try:
            os.set_blocking(fd, False)
        except OSError as exc:
            raise _WorkerDeadError(f"ideogram worker stdin non-blocking failed: {exc}") from exc
        view = memoryview(data)
        sent = 0
        while sent < len(data):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _WorkerTimeoutError("ideogram worker write timed out")
            try:
                _, writable, _ = select.select([], [fd], [], remaining)
            except InterruptedError:
                continue
            except (OSError, ValueError) as exc:
                raise _WorkerDeadError(f"ideogram worker stdin select failed: {exc}") from exc
            if not writable:
                raise _WorkerTimeoutError("ideogram worker write timed out")
            try:
                n = os.write(fd, view[sent:])
            except (BlockingIOError, InterruptedError):
                continue
            except (BrokenPipeError, OSError) as exc:
                raise _WorkerDeadError(f"ideogram worker write failed: {exc}") from exc
            if n <= 0:
                raise _WorkerDeadError("ideogram worker write returned 0 bytes")
            sent += n

    def _stop_locked(self, graceful=True):
        with self._state_lock:
            proc = self._proc
            self._proc = None
        stderr_thread = self._stderr_thread
        self._stderr_thread = None
        if proc is None:
            self._buf.clear()
            return
        if graceful and proc.poll() is None and proc.stdin is not None:
            deadline = time.monotonic() + 2.0
            try:
                with self._state_lock:
                    self._proc = proc
                self._write_line_locked({"cmd": "quit"}, deadline=deadline)
                while time.monotonic() < deadline:
                    raw = self._read_line_locked(deadline, max_bytes=65536)
                    try:
                        obj = json.loads(raw.decode("utf-8"))
                    except (ValueError, UnicodeError):
                        continue
                    if isinstance(obj, dict) and obj.get("event") == "bye":
                        self.saw_bye = True
                        break
            except (_WorkerDeadError, _WorkerTimeoutError):
                pass
            finally:
                with self._state_lock:
                    self._proc = None
        self._buf.clear()
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        if proc.poll() is None:
            if graceful:
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    try:
                        proc.terminate()
                        proc.wait(timeout=2.0)
                    except (OSError, subprocess.TimeoutExpired):
                        try:
                            proc.kill()
                            proc.wait(timeout=2.0)
                        except (OSError, subprocess.TimeoutExpired):
                            pass
            else:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        proc.kill()
                        proc.wait(timeout=2.0)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
        if stderr_thread is not None:
            stderr_thread.join(timeout=2.0)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    def _start_locked(self):
        with self._state_lock:
            closed = self._closed
        if closed:
            raise AdapterError("ideogram worker is closed", 503)
        self._stop_locked(graceful=False)
        with self._stderr_lock:
            self._stderr_ring.clear()
        if self._popen_factory is not None:
            proc = self._popen_factory(self.command)
        else:
            proc = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
        with self._state_lock:
            self._proc = proc
        if proc.stderr is not None:
            t = threading.Thread(target=self._drain_stderr, args=(proc.stderr,), daemon=True)
            self._stderr_thread = t
            t.start()
        deadline = time.monotonic() + self.ready_timeout
        try:
            raw = self._read_line_locked(deadline, max_bytes=1024 * 1024)
            obj = json.loads(raw.decode("utf-8"))
        except (_WorkerDeadError, _WorkerTimeoutError, ValueError, UnicodeError) as exc:
            tail = self._stderr_tail()
            self._stop_locked(graceful=False)
            detail = f"{exc} (stderr: {tail})" if tail else str(exc)
            raise RuntimeError(f"ideogram worker failed to become ready: {detail}") from exc
        if not isinstance(obj, dict):
            self._stop_locked(graceful=False)
            raise RuntimeError("ideogram worker emitted invalid ready line")
        if obj.get("ok") is False or ("error" in obj and obj["error"] is not None):
            msg = str(obj.get("error", "unknown startup error"))
            self._stop_locked(graceful=False)
            raise RuntimeError(f"ideogram worker failed during startup: {msg}")
        if obj.get("event") != "ready":
            self._stop_locked(graceful=False)
            raise RuntimeError(f"ideogram worker emitted unexpected startup event: {obj!r}")
        with self._state_lock:
            self._ready_info = {
                "model": obj.get("model"),
                "backend": obj.get("backend"),
                "unpacked_fp8": obj.get("unpacked_fp8"),
            }
        self.start_count += 1
        return obj

    def start(self):
        self._acquire_fifo()
        try:
            return self._start_locked()
        finally:
            self._release_fifo()

    def request(self, payload):
        req_id = payload.get("id")
        if not isinstance(req_id, str) or not req_id:
            raise AdapterError("worker request missing id", 500)
        self._acquire_fifo()
        try:
            with self._state_lock:
                closed = self._closed
                proc = self._proc
            if closed:
                raise AdapterError("ideogram worker is closed", 503)
            if proc is None or proc.poll() is not None:
                try:
                    self._start_locked()
                except RuntimeError as exc:
                    raise AdapterError(str(exc), 502) from exc
            deadline = time.monotonic() + self.request_timeout
            try:
                self._write_line_locked(payload, deadline=deadline)
                raw = self._read_line_locked(deadline)
            except _WorkerTimeoutError:
                self._stop_locked(graceful=False)
                raise AdapterError("ideogram worker request timed out", 504)
            except _WorkerDeadError as exc:
                self._stop_locked(graceful=False)
                raise AdapterError(str(exc), 502) from exc
            try:
                obj = json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeError) as exc:
                self._stop_locked(graceful=False)
                raise AdapterError("ideogram worker returned invalid JSON", 502) from exc
            if not isinstance(obj, dict):
                self._stop_locked(graceful=False)
                raise AdapterError("ideogram worker returned non-object response", 502)
            resp_id = obj.get("id")
            if resp_id != req_id:
                self._stop_locked(graceful=False)
                raise AdapterError(
                    f"ideogram worker response id mismatch (expected {req_id!r}, got {resp_id!r})",
                    502,
                )
            if obj.get("ok") is False or ("error" in obj and obj["error"] is not None):
                err_msg = str(obj.get("error", "worker error"))
                if obj.get("fatal"):
                    self._stop_locked(graceful=False)
                    raise AdapterError(err_msg, 502)
                raise AdapterError(err_msg, _classify_worker_error(err_msg))
            if obj.get("ok") is not True:
                self._stop_locked(graceful=False)
                raise AdapterError("ideogram worker response missing ok=true", 502)
            images_b64 = obj.get("images_b64")
            if (
                not isinstance(images_b64, list)
                or not images_b64
                or not all(isinstance(x, str) and x for x in images_b64)
            ):
                raise AdapterError("ideogram worker response missing images_b64 list", 502)
            return obj
        finally:
            self._release_fifo()

    def close(self):
        with self._state_lock:
            self._closed = True
        self._acquire_fifo()
        try:
            self._stop_locked(graceful=True)
        finally:
            self._release_fifo()


class IdeogramHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    timeout = 30.0

    def log_message(self, format, *args):
        return

    def _authenticated(self):
        return hmac.compare_digest(
            self.headers.get("Authorization", ""),
            "Bearer " + self.server.api_key,
        )

    def _json_response(self, status, body):
        data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = True

    def _error_response(self, status, message):
        err_type = "invalid_request_error" if status < 500 else "server_error"
        self._json_response(status, {"error": {"message": message, "type": err_type}})

    def _read_raw_body(self):
        if self.headers.get("Transfer-Encoding"):
            raise AdapterError("Transfer-Encoding is not supported", 400)
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1:
            raise AdapterError("one Content-Length header is required", 400)
        raw_len = lengths[0].strip()
        if not (raw_len.isascii() and raw_len.isdigit()):
            raise AdapterError("invalid Content-Length", 400)
        length = int(raw_len)
        if length > self.server.max_body:
            raise AdapterError("request body exceeds limit", 413)
        if length <= 0:
            raise AdapterError("request body must not be empty", 400)
        data = self.rfile.read(length)
        if len(data) != length:
            raise AdapterError("incomplete request body", 400)
        return data

    def _parse_json_bytes(self, data):
        def _reject_constant(token):
            raise ValueError(f"invalid JSON constant: {token}")

        try:
            payload = json.loads(data.decode("utf-8"), parse_constant=_reject_constant)
        except (ValueError, UnicodeError):
            raise AdapterError("invalid JSON request", 400)
        if not isinstance(payload, dict):
            raise AdapterError("request payload must be a JSON object", 400)
        return payload

    def _format_images_response(self, worker_resp):
        raw_timings = worker_resp.get("timings")
        timings = raw_timings if isinstance(raw_timings, dict) else {}
        return {
            "created": int(time.time()),
            "data": [{"b64_json": b64} for b64 in worker_resp["images_b64"]],
            "usage": {"timings": timings},
        }

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/health":
            self._json_response(200, self.server.worker.health_snapshot(self.server.model_id))
            return
        if path.startswith("/v1/"):
            if not self._authenticated():
                self._error_response(401, "unauthorized")
                return
            if path == "/v1/models":
                self._json_response(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": alias,
                                "object": "model",
                                "owned_by": "ideogram",
                            }
                            for alias in self.server.model_aliases
                        ],
                    },
                )
                return
        self._error_response(404, "not found")

    def do_POST(self):
        path = urlsplit(self.path).path
        if path.startswith("/v1/") and not self._authenticated():
            self._error_response(401, "unauthorized")
            return
        if path not in ("/v1/images/generations", "/v1/images/edits"):
            self._error_response(404, "not found")
            return
        try:
            raw_ct = self.headers.get("Content-Type", "")
            media_type = parse_header_value(raw_ct)[0] if raw_ct else ""
            raw_body = self._read_raw_body()

            if path == "/v1/images/generations":
                if media_type and media_type != "application/json":
                    raise AdapterError("generations endpoint expects application/json", 400)
                payload = self._parse_json_bytes(raw_body)
                worker_req = prepare_generation_request(
                    payload,
                    default_steps=self.server.default_steps,
                    default_teacache=self.server.default_teacache,
                    min_dim=self.server.min_dim,
                )
            else:
                if media_type == "multipart/form-data":
                    fields, files = parse_multipart_form_data(raw_ct, raw_body)
                    worker_req = prepare_edit_request_multipart(
                        fields,
                        files,
                        default_steps=self.server.default_steps,
                        default_teacache=self.server.default_teacache,
                        min_dim=self.server.min_dim,
                    )
                elif media_type in ("", "application/json"):
                    payload = self._parse_json_bytes(raw_body)
                    worker_req = prepare_edit_request_json(
                        payload,
                        default_steps=self.server.default_steps,
                        default_teacache=self.server.default_teacache,
                        min_dim=self.server.min_dim,
                    )
                else:
                    raise AdapterError(
                        "edits endpoint expects multipart/form-data or application/json", 400
                    )

            worker_resp = self.server.worker.request(worker_req)
            self._json_response(200, self._format_images_response(worker_resp))
        except AdapterError as exc:
            self._error_response(exc.status, str(exc))
        except Exception:
            self._error_response(500, "internal server error")


class IdeogramAdapterServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        address,
        worker,
        api_key,
        *,
        model_id=DEFAULT_MODEL_ID,
        model_aliases=(DEFAULT_MODEL_ID, "ideogram"),
        default_steps=DEFAULT_STEPS,
        default_teacache=DEFAULT_TEACACHE,
        max_body=MAX_BODY,
        min_dim=MIN_DIM,
    ):
        self.worker = worker
        self.api_key = api_key
        self.model_id = model_id
        self.model_aliases = tuple(model_aliases)
        self.default_steps = int(default_steps)
        self.default_teacache = float(default_teacache)
        self.max_body = int(max_body)
        self.min_dim = int(min_dim)
        self.address_family = socket.AF_INET6 if ":" in address[0] else socket.AF_INET
        super().__init__(address, IdeogramHandler)


# ---- Pure CPU offline self-test (pipe-backed mock worker, zero GPU) ----

class _PipeMockPopen:
    """In-process pipe-backed mock worker exercising real os.pipe/select/stderr paths."""

    def __init__(self, handler_fn, ready_event=None, stderr_banner=b"mock ideogram stderr ready\n"):
        in_r, in_w = os.pipe()
        out_r, out_w = os.pipe()
        err_r, err_w = os.pipe()
        self._in_r = in_r
        self._out_w = out_w
        self._err_w = err_w
        self._handler_fn = handler_fn
        self._ready_event = ready_event or {
            "event": "ready",
            "model": "ideogram-4.6-dev",
            "backend": "metal4-mock",
            "unpacked_fp8": True,
        }
        self._stderr_banner = stderr_banner
        self._rc = None
        self._lock = threading.Lock()
        self._stopped = threading.Event()
        self.stdin = os.fdopen(in_w, "wb", buffering=0)
        self.stdout = os.fdopen(out_r, "rb", buffering=0)
        self.stderr = os.fdopen(err_r, "rb", buffering=0)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _safe_close(self, attr):
        with self._lock:
            fd = getattr(self, attr)
            if fd is not None:
                setattr(self, attr, None)
                try:
                    os.close(fd)
                except OSError:
                    pass

    def _write_fd(self, fd, data):
        view = memoryview(data)
        sent = 0
        while sent < len(data):
            n = os.write(fd, view[sent:])
            if n <= 0:
                raise OSError("short write")
            sent += n

    def _run(self):
        try:
            if self._stderr_banner and self._err_w is not None:
                self._write_fd(self._err_w, self._stderr_banner)
            if self._out_w is not None:
                ready_line = (json.dumps(self._ready_event, separators=(",", ":")) + "\n").encode("utf-8")
                self._write_fd(self._out_w, ready_line)
            buf = bytearray()
            while not self._stopped.is_set():
                fd = self._in_r
                if fd is None:
                    break
                readable, _, _ = select.select([fd], [], [], 0.1)
                if not readable:
                    continue
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                buf.extend(chunk)
                while True:
                    nl = buf.find(b"\n")
                    if nl < 0:
                        break
                    line = bytes(buf[:nl])
                    del buf[: nl + 1]
                    req = json.loads(line.decode("utf-8"))
                    if req.get("cmd") == "quit":
                        out_fd = self._out_w
                        if out_fd is not None:
                            self._write_fd(out_fd, b'{"event":"bye"}\n')
                        self._rc = 0
                        return
                    resp = self._handler_fn(req)
                    if resp is None:
                        self._rc = 1
                        return
                    out_fd = self._out_w
                    if out_fd is None:
                        return
                    data = (json.dumps(resp, separators=(",", ":")) + "\n").encode("utf-8")
                    self._write_fd(out_fd, data)
        except OSError:
            if self._rc is None:
                self._rc = 1
        finally:
            if self._rc is None:
                self._rc = 0
            self._safe_close("_in_r")
            self._safe_close("_out_w")
            self._safe_close("_err_w")

    def poll(self):
        if self._thread.is_alive():
            return None
        return 0 if self._rc is None else self._rc

    def wait(self, timeout=None):
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            raise subprocess.TimeoutExpired("mock", timeout)
        return 0 if self._rc is None else self._rc

    def terminate(self):
        self._stopped.set()
        self._safe_close("_out_w")
        self._safe_close("_err_w")
        self._safe_close("_in_r")

    def kill(self):
        self.terminate()


def _encode_multipart(boundary, fields, files):
    chunks = []
    delim = f"--{boundary}".encode("ascii")
    for name, value in fields:
        chunks.append(delim + b"\r\n")
        chunks.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        chunks.append(str(value).encode("utf-8") + b"\r\n")
    for name, filename, content_type, data in files:
        escaped = filename.replace("\\", "\\\\").replace('"', '\\"')
        chunks.append(delim + b"\r\n")
        chunks.append(
            f'Content-Disposition: form-data; name="{name}"; filename="{escaped}"\r\n'.encode("utf-8")
        )
        if content_type:
            chunks.append(f"Content-Type: {content_type}\r\n".encode("ascii"))
        chunks.append(b"\r\n")
        chunks.append(data + b"\r\n")
    chunks.append(delim + b"--\r\n")
    return f'multipart/form-data; boundary="{boundary}"', b"".join(chunks)


def _http_call(port, method, path, *, body=None, headers=None, raw_body=None):
    url = f"http://127.0.0.1:{port}{path}"
    data = raw_body if raw_body is not None else (json.dumps(body).encode("utf-8") if body is not None else None)
    req = urllib.request.Request(url, data=data, method=method)
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    if body is not None and raw_body is None and "Content-Type" not in (headers or {}):
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def self_test():
    # 1. Auth resolution & non-loopback fail-closed CLI check (rc=2).
    assert is_loopback_host("127.0.0.1") and is_loopback_host("::1") and is_loopback_host("localhost")
    assert not is_loopback_host("0.0.0.0")
    assert resolve_api_key("127.0.0.1", {}) == "local"
    assert resolve_api_key("127.0.0.1", {"NANOATTENTION_API_KEY": "k1"}) == "k1"
    assert resolve_api_key("0.0.0.0", {"NANOATTENTION_API_KEY": "secret"}) == "secret"
    for bad_env in ({}, {"NANOATTENTION_API_KEY": ""}, {"NANOATTENTION_API_KEY": "local"}):
        try:
            resolve_api_key("0.0.0.0", bad_env)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad_env!r}")

    clean_env = dict(os.environ)
    clean_env.pop("NANOATTENTION_API_KEY", None)
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--host", "0.0.0.0", "--model", "/nonexistent"],
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == 2, f"expected rc=2, got {proc.returncode}: {proc.stderr!r}"

    # 2. Command builder & model aliases.
    cmd = build_native_command(
        "/bin/nano-ideogram", "/models/ideogram-4.6-ckpt", unpack_fp8=False, min_image_side=512
    )
    assert cmd == [
        "/bin/nano-ideogram", "serve", "--model", "/models/ideogram-4.6-ckpt",
        "--no-unpack-fp8", "--min-image-side", "512",
    ]
    assert build_native_command("/bin/nano-ideogram", "/models/m", unpack_fp8=True) == [
        "/bin/nano-ideogram", "serve", "--model", "/models/m", "--unpack-fp8",
    ]
    aliases = derive_model_aliases("/models/ideogram-4.6-ckpt")
    assert aliases == ("ideogram-4.6-ckpt", "ideogram-4.6-dev", "ideogram")
    assert derive_model_aliases("/models/ideogram-4.6-dev") == ("ideogram-4.6-dev", "ideogram")

    # 3. Multipart parser edge cases (preamble, epilogue, embedded fake boundary, escapes, errors).
    png_1 = b"\x89PNG\r\n\x1a\nFAKE1\r\n--TestBoundX\r\nTAIL"
    png_2 = b"\x89PNG\r\n\x1a\nFAKE2\x00\xff\xfe\r\n"
    mask_bytes = b"\x89PNG\r\n\x1a\nMASKDATA"
    ct, mp_raw = _encode_multipart(
        "TestBound",
        [("prompt", "relight the mug"), ("steps", "8")],
        [
            ("image[]", 'a "quoted" \\ name.png', "image/png", png_1),
            ("image[]", "b.png", "image/png", png_2),
            ("mask", "mask.png", "image/png", mask_bytes),
        ],
    )
    mp_with_wrap = b"preamble ignored\r\n" + mp_raw + b"epilogue ignored"
    fields, files = parse_multipart_form_data(ct, mp_with_wrap)
    assert fields == {"prompt": ["relight the mug"], "steps": ["8"]}
    assert len(files) == 3
    assert files[0][1] == 'a "quoted" \\ name.png' and files[0][3] == png_1
    assert files[1][3] == png_2
    assert files[2][0] == "mask" and files[2][3] == mask_bytes

    for bad_ct, bad_body in (
        ("application/json", b"{}"),
        ("multipart/form-data", mp_raw),
        ('multipart/form-data; boundary="TestBound"', mp_raw[:-6]),  # truncated closing boundary
        ('multipart/form-data; boundary="TestBound"', b"no boundary here"),
        (
            'multipart/form-data; boundary="B"',
            b'--B\r\nContent-Disposition: form-data; name="prompt"\r\n\r\n\xff\xfe\r\n--B--\r\n',
        ),
    ):
        try:
            parse_multipart_form_data(bad_ct, bad_body)
        except AdapterError as exc:
            assert exc.status == 400
        else:
            raise AssertionError(f"expected 400 for malformed multipart: {bad_ct!r}")

    # 4. Live HTTP server with pipe-backed mock worker.
    seen_requests = []
    mode = {"action": "ok"}
    req_lock = threading.Lock()
    active_count = {"n": 0, "max": 0}
    order_log = []
    gate = threading.Event()
    gate.set()

    def mock_handle(req):
        with req_lock:
            seen_requests.append(copy.deepcopy(req))
            order_log.append(req["id"])
            active_count["n"] += 1
            if active_count["n"] > active_count["max"]:
                active_count["max"] = active_count["n"]
        try:
            if not gate.is_set():
                gate.wait(timeout=5.0)
            act = mode["action"]
            if act == "bad_req":
                return {"id": req["id"], "ok": False, "error": "InvalidArgument: bad prompt", "fatal": False}
            if act == "internal_err":
                return {"id": req["id"], "ok": False, "error": "InternalFailure: boom", "fatal": False}
            if act == "fatal_err":
                mode["action"] = "ok"
                return {"id": req["id"], "ok": False, "error": "MetalDeviceLost", "fatal": True}
            if act == "crash":
                mode["action"] = "ok"
                return None
            if act == "bad_id":
                mode["action"] = "ok"
                return {"id": "wrong-id", "ok": True, "images_b64": ["QQ=="]}
            n = req.get("num_images", 1)
            imgs = [
                base64.b64encode(f"PNG:{req['id']}:{i}".encode("ascii")).decode("ascii")
                for i in range(n)
            ]
            return {
                "id": req["id"],
                "ok": True,
                "width": req.get("width", 768),
                "height": req.get("height", 768),
                "images_b64": imgs,
                "timings": {"total_ms": 12.5, "dit_ms": 10.0},
            }
        finally:
            with req_lock:
                active_count["n"] -= 1

    worker = IdeogramSubprocessWorker(
        cmd,
        ready_timeout=5.0,
        request_timeout=5.0,
        popen_factory=lambda _cmd: _PipeMockPopen(mock_handle),
    )
    worker.start()

    api_key = "test-secret"
    server = IdeogramAdapterServer(
        ("127.0.0.1", 0),
        worker,
        api_key,
        model_id=aliases[0],
        model_aliases=aliases,
        default_steps=DEFAULT_STEPS,
        default_teacache=DEFAULT_TEACACHE,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_port
    auth = {"Authorization": f"Bearer {api_key}"}

    try:
        # /health unauthenticated
        st, body = _http_call(port, "GET", "/health")
        assert st == 200 and body == {
            "status": "ok",
            "model": "ideogram-4.6-ckpt",
            "backend": "metal4-mock",
            "unpacked_fp8": True,
            "worker_alive": True,
        }

        # /v1/models auth check
        st, _ = _http_call(port, "GET", "/v1/models")
        assert st == 401
        st, _ = _http_call(port, "GET", "/v1/models", headers={"Authorization": "Bearer wrong"})
        assert st == 401
        st, models = _http_call(port, "GET", "/v1/models", headers=auth)
        assert st == 200
        assert [m["id"] for m in models["data"]] == ["ideogram-4.6-ckpt", "ideogram-4.6-dev", "ideogram"]
        assert all(m["owned_by"] == "ideogram" for m in models["data"])

        # /v1/images/generations auth check
        st, _ = _http_call(port, "POST", "/v1/images/generations", body={"prompt": "a cat"})
        assert st == 401

        # Single generation with defaults
        st, res = _http_call(
            port,
            "POST",
            "/v1/images/generations",
            headers=auth,
            body={"prompt": "a brass teapot"},
        )
        assert st == 200
        assert isinstance(res["created"], int)
        assert len(res["data"]) == 1 and "b64_json" in res["data"][0]
        assert res["usage"] == {"timings": {"total_ms": 12.5, "dit_ms": 10.0}}
        last = seen_requests[-1]
        assert last["prompt"] == "a brass teapot"
        assert last["width"] == 1024 and last["height"] == 1024
        assert last["steps"] == 12 and last["num_images"] == 1
        assert last["teacache"] == 0.0 and last["strength"] == 1.0
        assert last["snapback"] is False
        assert 0 <= last["seed"] <= MAX_SEED
        assert "init_image_b64" not in last and "ref_images_b64" not in last and "mask_b64" not in last

        # n=2 + teacache + strength + init_image + hires_*
        init_b64 = base64.b64encode(png_1).decode("ascii")
        st, res = _http_call(
            port,
            "POST",
            "/v1/images/generations",
            headers=auth,
            body={
                "prompt": "sunlit workshop",
                "n": 2,
                "size": "1536x1536",
                "steps": 16,
                "seed": 42,
                "teacache": 0.25,
                "strength": 0.75,
                "init_image": f"data:image/png;base64,{init_b64}",
                "hires_size": "2048x2048",
                "hires_steps": 6,
                "hires_strength": 0.5,
                "response_format": "b64_json",
            },
        )
        assert st == 200 and len(res["data"]) == 2
        last = seen_requests[-1]
        assert last["width"] == 1536 and last["height"] == 1536
        assert last["steps"] == 16 and last["seed"] == 42 and last["num_images"] == 2
        assert last["teacache"] == 0.25 and last["strength"] == 0.75
        assert last["init_image_b64"] == init_b64
        assert last["hires_width"] == 2048 and last["hires_height"] == 2048
        assert last["hires_steps"] == 6 and last["hires_strength"] == 0.5

        # Generations validation 400s
        for bad_gen in (
            {"prompt": ""},
            {"prompt": "   "},
            {"prompt": "x", "size": "1000x1000"},       # not % 16
            {"prompt": "x", "size": "240x1024"},        # < 256
            {"prompt": "x", "size": "8208x1024"},       # > 8192
            {"prompt": "x", "size": "4096x4112"},       # > 4096*4096
            {"prompt": "x", "size": "invalid"},
            {"prompt": "x", "response_format": "url"},
            {"prompt": "x", "n": 0},
            {"prompt": "x", "n": 5},
            {"prompt": "x", "n": True},
            {"prompt": "x", "steps": 0},
            {"prompt": "x", "steps": 101},
            {"prompt": "x", "steps": False},
            {"prompt": "x", "teacache": -0.1},
            {"prompt": "x", "teacache": 1.1},
            {"prompt": "x", "strength": 0.0},
            {"prompt": "x", "strength": 1.1},
            {"prompt": "x", "init_image": "https://example.com/a.png"},
            {"prompt": "x", "init_image": "data:image/svg+xml;base64,QQ=="},
            {"prompt": "x", "init_image": "!!!bad!!!"},
            {"prompt": "x", "hires_size": "1000x1000"},
        ):
            st, _ = _http_call(port, "POST", "/v1/images/generations", headers=auth, body=bad_gen)
            assert st == 400, f"expected 400 for {bad_gen!r}, got {st}"

        # /v1/images/edits via multipart/form-data (2 images + mask, omitted size -> worker infers)
        mp_ct, mp_body = _encode_multipart(
            "EditBound123",
            [
                ("prompt", "make the sky dramatic"),
                ("n", "2"),
                ("steps", "10"),
                ("seed", "99"),
                ("teacache", "0.2"),
                ("strength", "0.9"),
                ("response_format", "b64_json"),
            ],
            [
                ("image[]", "ref1.png", "image/png", png_1),
                ("image[]", "ref2.png", "image/png", png_2),
                ("mask", "mask.png", "image/png", mask_bytes),
            ],
        )
        st, res = _http_call(
            port,
            "POST",
            "/v1/images/edits",
            headers=dict(auth, **{"Content-Type": mp_ct}),
            raw_body=mp_body,
        )
        assert st == 200 and len(res["data"]) == 2
        last = seen_requests[-1]
        assert last["prompt"] == "make the sky dramatic"
        assert "width" not in last and "height" not in last
        assert last["snapback"] is True  # edit default
        assert last["steps"] == 10 and last["seed"] == 99 and last["num_images"] == 2
        assert last["teacache"] == 0.2 and last["strength"] == 0.9
        assert [base64.b64decode(x) for x in last["ref_images_b64"]] == [png_1, png_2]
        assert base64.b64decode(last["mask_b64"]) == mask_bytes

        # /v1/images/edits via multipart/form-data with explicit size + snapback=false
        mp_ct2, mp_body2 = _encode_multipart(
            "EditBound456",
            [("prompt", "swap color"), ("size", "1024x1024"), ("snapback", "false")],
            [("image", "ref.png", "image/png", png_1)],
        )
        st, res = _http_call(
            port,
            "POST",
            "/v1/images/edits",
            headers=dict(auth, **{"Content-Type": mp_ct2}),
            raw_body=mp_body2,
        )
        assert st == 200
        last = seen_requests[-1]
        assert last["width"] == 1024 and last["height"] == 1024 and last["snapback"] is False

        # /v1/images/edits via JSON (images list + mask)
        st, res = _http_call(
            port,
            "POST",
            "/v1/images/edits",
            headers=auth,
            body={
                "prompt": "json edit",
                "images": [
                    f"data:image/png;base64,{base64.b64encode(png_1).decode('ascii')}",
                    base64.b64encode(png_2).decode("ascii"),
                ],
                "mask": base64.b64encode(mask_bytes).decode("ascii"),
                "n": 1,
            },
        )
        assert st == 200 and len(res["data"]) == 1
        last = seen_requests[-1]
        assert "width" not in last and "height" not in last
        assert last["snapback"] is True
        assert [base64.b64decode(x) for x in last["ref_images_b64"]] == [png_1, png_2]
        assert base64.b64decode(last["mask_b64"]) == mask_bytes

        # /v1/images/edits validation 400s
        for bad_edit in (
            {"prompt": "no image"},
            {"prompt": "both", "image": init_b64, "images": [init_b64]},
            {"prompt": "too many", "images": [init_b64] * 5},
            {"prompt": "url", "image": init_b64, "response_format": "url"},
            {"prompt": "bad snap", "image": init_b64, "snapback": "yes"},
        ):
            st, _ = _http_call(port, "POST", "/v1/images/edits", headers=auth, body=bad_edit)
            assert st == 400, f"expected 400 for {bad_edit!r}, got {st}"

        # Transfer-Encoding rejected, invalid JSON rejected
        st, _ = _http_call(port, "POST", "/v1/images/generations", headers=auth, raw_body=b"{bad")
        assert st == 400
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            sock.sendall(
                (
                    "POST /v1/images/generations HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{port}\r\n"
                    f"Authorization: {auth['Authorization']}\r\n"
                    "Transfer-Encoding: chunked\r\n"
                    "Connection: close\r\n\r\n"
                    "0\r\n\r\n"
                ).encode("ascii")
            )
            raw_resp = b""
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                raw_resp += chunk
        assert raw_resp.startswith(b"HTTP/1.0 400") or raw_resp.startswith(b"HTTP/1.1 400"), raw_resp[:64]

        # Non-fatal worker errors keep worker alive (start_count stays 1)
        assert worker.start_count == 1
        mode["action"] = "bad_req"
        st, err = _http_call(port, "POST", "/v1/images/generations", headers=auth, body={"prompt": "x"})
        assert st == 400 and "InvalidArgument" in err["error"]["message"] and worker.start_count == 1

        mode["action"] = "internal_err"
        st, err = _http_call(port, "POST", "/v1/images/generations", headers=auth, body={"prompt": "x"})
        assert st == 500 and worker.start_count == 1

        # FIFO serialization test across 3 queued worker requests
        mode["action"] = "ok"
        order_log.clear()
        active_count["max"] = 0
        gate.clear()
        results = {}

        def run_req(rid):
            results[rid] = worker.request({"id": rid, "prompt": rid, "num_images": 1})

        threads = []
        for rid in ("fifo-1", "fifo-2", "fifo-3"):
            t = threading.Thread(target=run_req, args=(rid,))
            t.start()
            threads.append(t)
            time.sleep(0.02)
        gate.set()
        for t in threads:
            t.join(timeout=5.0)
            assert not t.is_alive()
        assert order_log == ["fifo-1", "fifo-2", "fifo-3"], f"bad FIFO order: {order_log!r}"
        assert active_count["max"] == 1
        assert all(results[r]["id"] == r for r in ("fifo-1", "fifo-2", "fifo-3"))

        # Response ID mismatch tears down worker with 502; next request auto-restarts
        mode["action"] = "bad_id"
        st, _ = _http_call(port, "POST", "/v1/images/generations", headers=auth, body={"prompt": "x"})
        assert st == 502 and not worker.alive and worker.start_count == 1
        st, res = _http_call(port, "POST", "/v1/images/generations", headers=auth, body={"prompt": "x"})
        assert st == 200 and worker.start_count == 2

        # Worker crash (EOF) -> 502 -> auto-restart
        mode["action"] = "crash"
        st, _ = _http_call(port, "POST", "/v1/images/generations", headers=auth, body={"prompt": "x"})
        assert st == 502 and not worker.alive and worker.start_count == 2
        st, hbody = _http_call(port, "GET", "/health")
        assert st == 200 and hbody["worker_alive"] is False
        st, res = _http_call(port, "POST", "/v1/images/generations", headers=auth, body={"prompt": "x"})
        assert st == 200 and worker.start_count == 3 and worker.alive

        # Fatal worker error -> 502 -> torn down -> auto-restart
        mode["action"] = "fatal_err"
        st, err = _http_call(port, "POST", "/v1/images/generations", headers=auth, body={"prompt": "x"})
        assert st == 502 and "MetalDeviceLost" in err["error"]["message"]
        assert not worker.alive and worker.start_count == 3
        st, res = _http_call(port, "POST", "/v1/images/generations", headers=auth, body={"prompt": "x"})
        assert st == 200 and worker.start_count == 4 and worker.alive
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        worker.close()

    assert worker.saw_bye, "expected graceful quit -> bye handshake on shutdown"
    print(
        "SELF-TEST PASS: auth (fail-closed rc=2, 401/200), /health, /v1/models, "
        "/v1/images/generations, /v1/images/edits (multipart + JSON), "
        "FIFO serialization, crash/fatal/mismatch 502 + auto-restart, quit/bye shutdown"
    )
    return 0


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", type=Path, help="Ideogram checkpoint directory")
    ap.add_argument(
        "--binary",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "zig-out/bin/nano-ideogram",
        help="path to nano-ideogram binary (default: zig-out/bin/nano-ideogram)",
    )
    ap.add_argument("--host", default=DEFAULT_HOST, help=f"bind host (default: {DEFAULT_HOST})")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"bind port (default: {DEFAULT_PORT})")
    ap.add_argument("--model-id", default=None, help="primary model ID override for /v1/models and /health")
    ap.add_argument(
        "--default-steps",
        type=int,
        default=DEFAULT_STEPS,
        help=f"default inference steps (default: {DEFAULT_STEPS})",
    )
    ap.add_argument(
        "--default-teacache",
        type=float,
        default=DEFAULT_TEACACHE,
        help=f"default teacache threshold 0.0..1.0 (default: {DEFAULT_TEACACHE})",
    )
    fp8_group = ap.add_mutually_exclusive_group()
    fp8_group.add_argument("--unpack-fp8", dest="unpack_fp8", action="store_true", help="pass --unpack-fp8 to worker")
    fp8_group.add_argument("--no-unpack-fp8", dest="unpack_fp8", action="store_false", help="pass --no-unpack-fp8 to worker")
    ap.set_defaults(unpack_fp8=None)
    ap.add_argument("--min-image-side", type=int, default=None, help="optional --min-image-side override for worker")
    ap.add_argument(
        "--ready-timeout",
        type=float,
        default=DEFAULT_READY_TIMEOUT,
        help=f"worker startup ready timeout seconds (default: {DEFAULT_READY_TIMEOUT})",
    )
    ap.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_REQUEST_TIMEOUT,
        help=f"per-request timeout seconds (default: {DEFAULT_REQUEST_TIMEOUT})",
    )
    ap.add_argument("--self-test", action="store_true", help="run offline pipe-mocked self-test")
    args = ap.parse_args()

    if args.self_test:
        raise SystemExit(self_test())

    try:
        api_key = resolve_api_key(args.host)
    except ValueError as exc:
        print(f"ideogram_adapter: {exc}", file=sys.stderr)
        raise SystemExit(2)

    if args.model is None:
        ap.error("--model CHECKPOINT is required unless --self-test is passed")
    if not (0 <= args.port <= 65535):
        ap.error("--port must be in 0..65535")
    if not (MIN_STEPS <= args.default_steps <= MAX_STEPS):
        ap.error(f"--default-steps must be in {MIN_STEPS}..{MAX_STEPS}")
    if not math.isfinite(args.default_teacache) or not (0.0 <= args.default_teacache <= 1.0):
        ap.error("--default-teacache must be finite and in 0.0..1.0")
    if args.min_image_side is not None and args.min_image_side <= 0:
        ap.error("--min-image-side must be > 0")
    if not math.isfinite(args.ready_timeout) or args.ready_timeout <= 0:
        ap.error("--ready-timeout must be finite and > 0")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        ap.error("--timeout must be finite and > 0")

    ckpt = args.model.resolve()
    aliases = derive_model_aliases(ckpt, model_id=args.model_id)
    cmd = build_native_command(
        args.binary.resolve(),
        ckpt,
        unpack_fp8=args.unpack_fp8,
        min_image_side=args.min_image_side,
    )
    worker = IdeogramSubprocessWorker(
        cmd,
        ready_timeout=args.ready_timeout,
        request_timeout=args.timeout,
    )
    worker.start()

    server = IdeogramAdapterServer(
        (args.host, args.port),
        worker,
        api_key,
        model_id=aliases[0],
        model_aliases=aliases,
        default_steps=args.default_steps,
        default_teacache=args.default_teacache,
        min_dim=args.min_image_side if args.min_image_side is not None else MIN_DIM,
    )
    stopped = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *unused: stopped.set())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(
        json.dumps(
            {
                "event": "ready",
                "host": args.host,
                "port": server.server_port,
                "model": aliases[0],
                "aliases": list(aliases),
                "default_steps": args.default_steps,
                "default_teacache": args.default_teacache,
            }
        ),
        flush=True,
    )
    try:
        stopped.wait()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        worker.close()


if __name__ == "__main__":
    main()
