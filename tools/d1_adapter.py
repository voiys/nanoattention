#!/usr/bin/env python3
"""HTTP adapter speaking pi's `typesafe-system-one` protocol on `nano decide --serve`.

Pure Python 3 stdlib only (zero sibling or third-party imports).
Routes:
- GET  /health          (unauthenticated)
- GET  /v1/models       (Bearer auth)
- POST /v1/systemone    (Bearer auth)
- POST /v1/decide       (Bearer auth, alias of /v1/systemone)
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
import select
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid

MAX_BODY = 32 * 1024 * 1024
MAX_WORKER_LINE_BYTES = 16 * 1024 * 1024
MAX_IMAGE_BYTES = 20 * 1024 * 1024
READY_TIMEOUT = 300.0
DEFAULT_REQUEST_TIMEOUT = 120.0
DEFAULT_CONTEXT = 4096
STDERR_RING_BYTES = 16384
ALLOWED_ATTENTION = ("state", "set", "causal", "prompt")
ALLOWED_SCORE_READOUT = ("median", "mean", "argmax")
ASSET_FORMAT_EXT = {
    "png": ".png",
    "jpeg": ".jpg",
    "jpg": ".jpg",
}
DATA_URI_MIME_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
}
_ASCII_WHITESPACE_TABLE = str.maketrans("", "", " \t\r\n\f\v")
_CLIENT_ERROR_TOKENS = (
    "BadRequest",
    "Invalid",
    "Missing",
    "Empty",
    "Unsupported",
    "Duplicate",
    "BoxRequires",
    "ContextExhausted",
    "SequenceExceedsBatch",
    "TooManyVisualTokens",
    "Unknown",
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
        return source.get("NANOATTENTION_API_KEY", "local")
    key = source.get("NANOATTENTION_API_KEY", "").strip()
    if not key or key == "local":
        raise ValueError(
            "non-loopback bind requires NANOATTENTION_API_KEY to be explicitly set "
            "to a non-empty value != 'local'"
        )
    return key


def derive_model_aliases(checkpoint, model_id=None):
    primary = model_id.strip() if model_id else (Path(checkpoint).name or "d1-2B-MLX-4bit")
    out = []
    seen = set()
    for name in (primary, "d1-2b", "d1"):
        low = name.lower()
        if low not in seen:
            seen.add(low)
            out.append(name)
    return tuple(out)


def build_native_command(
    binary,
    model,
    context,
    *,
    attention=None,
    no_prefix_cache=False,
    knobs=None,
):
    cmd = [str(binary), "decide", str(model), "--serve", "--context", str(context)]
    if attention is not None:
        if attention not in ALLOWED_ATTENTION:
            raise ValueError(f"unsupported attention mode: {attention!r}")
        cmd += ["--attention", attention]
    if no_prefix_cache:
        cmd.append("--no-prefix-cache")
    if knobs is not None:
        cmd += ["--knobs", str(knobs)]
    return cmd


def _decode_base64_bytes(raw_b64):
    if not isinstance(raw_b64, str):
        raise AdapterError("image base64 payload must be a string", 400)
    compact = raw_b64.translate(_ASCII_WHITESPACE_TABLE)
    if not compact:
        raise AdapterError("image base64 payload must not be empty", 400)
    if (len(compact) // 4) * 3 > MAX_IMAGE_BYTES + 3:
        raise AdapterError("image exceeds size limit", 400)
    try:
        data = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError):
        raise AdapterError("invalid base64 image data", 400)
    if not data:
        raise AdapterError("decoded image is empty", 400)
    if len(data) > MAX_IMAGE_BYTES:
        raise AdapterError("image exceeds size limit", 400)
    return data


def _decode_data_uri(uri):
    if not isinstance(uri, str) or not uri.startswith("data:"):
        raise AdapterError("only data: image URIs are supported", 400)
    comma = uri.find(",")
    if comma < 0:
        raise AdapterError("invalid image data URI", 400)
    header = uri[:comma]
    b64_part = uri[comma + 1 :]
    if not header.endswith(";base64"):
        raise AdapterError("image data URI must be base64-encoded", 400)
    mime = header[5:-7].strip().lower()
    ext = DATA_URI_MIME_EXT.get(mime)
    if ext is None:
        raise AdapterError(f"unsupported image MIME type: {mime!r}", 400)
    return _decode_base64_bytes(b64_part), ext


def _write_temp_image(raw_bytes, ext, temp_files):
    fd = None
    path = None
    try:
        fd, path = tempfile.mkstemp(prefix="d1_img_", suffix=ext)
        temp_files.append(path)
        view = memoryview(raw_bytes)
        written = 0
        while written < len(raw_bytes):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("short write to temporary image file")
            written += n
    except OSError:
        raise AdapterError("failed to stage image data", 500)
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
    return path


def cleanup_temp_files(temp_files):
    for path in temp_files:
        try:
            os.unlink(path)
        except OSError:
            pass


def _is_image_url_entry(item):
    return isinstance(item, dict) and item.get("type") == "image_url"


def prepare_worker_request(payload, temp_files):
    """Validate a `typesafe-system-one` request and normalize it for `nano decide --serve`."""
    if not isinstance(payload, dict):
        raise AdapterError("request payload must be a JSON object", 400)
    if "media" in payload and payload["media"] is not None:
        raise AdapterError("direct media paths are not allowed", 400)

    raw_questions = payload.get("questions")
    if not isinstance(raw_questions, dict) or not raw_questions:
        raise AdapterError("questions must be a non-empty object", 400)
    questions = {}
    for qid, qval in raw_questions.items():
        if not isinstance(qid, str) or not qid:
            raise AdapterError("question id must be a non-empty string", 400)
        if not isinstance(qval, dict):
            raise AdapterError(f"question {qid!r} must be an object", 400)
        qtype = qval.get("type")
        if not isinstance(qtype, str) or not qtype:
            raise AdapterError(f"question {qid!r} requires a string type", 400)
        qcopy = copy.deepcopy(qval)
        if qtype == "bool":
            qcopy["type"] = "noul"
        questions[qid] = qcopy

    media_paths = []
    asset_keys = set()
    raw_assets = payload.get("assets")
    if raw_assets is not None:
        if not isinstance(raw_assets, dict):
            raise AdapterError("assets must be an object", 400)
        for key, asset in raw_assets.items():
            if not isinstance(key, str) or not key:
                raise AdapterError("asset key must be a non-empty string", 400)
            if not isinstance(asset, dict):
                raise AdapterError(f"asset {key!r} must be an object", 400)
            if asset.get("type") != "image":
                raise AdapterError(f"unsupported asset type for {key!r}", 400)
            fmt = asset.get("format")
            if not isinstance(fmt, str):
                raise AdapterError(f"asset {key!r} requires a string format", 400)
            ext = ASSET_FORMAT_EXT.get(fmt.strip().lower())
            if ext is None:
                raise AdapterError(f"unsupported image format for {key!r}", 400)
            raw_bytes = _decode_base64_bytes(asset.get("data_base64"))
            media_paths.append(_write_temp_image(raw_bytes, ext, temp_files))
            asset_keys.add(key)

    raw_images = payload.get("images")
    if raw_images is not None:
        if not isinstance(raw_images, list):
            raise AdapterError("images must be an array of data URIs", 400)
        for entry in raw_images:
            raw_bytes, ext = _decode_data_uri(entry)
            media_paths.append(_write_temp_image(raw_bytes, ext, temp_files))

    state = copy.deepcopy(payload.get("state"))
    if isinstance(state, list):
        idx = 0
        stripped = False
        if asset_keys:
            while idx < len(state) and isinstance(state[idx], str) and state[idx] in asset_keys:
                idx += 1
                stripped = True
        while idx < len(state) and _is_image_url_entry(state[idx]):
            img_obj = state[idx].get("image_url")
            if not isinstance(img_obj, dict) or not isinstance(img_obj.get("url"), str):
                raise AdapterError("image_url entry requires image_url.url string", 400)
            raw_bytes, ext = _decode_data_uri(img_obj["url"])
            media_paths.append(_write_temp_image(raw_bytes, ext, temp_files))
            idx += 1
            stripped = True
        if stripped:
            remaining = state[idx:]
            if len(remaining) == 0:
                state = None
            elif len(remaining) == 1:
                state = remaining[0]
            else:
                state = remaining

    worker_req = {"questions": questions}
    if state is not None:
        worker_req["state"] = state
    if media_paths:
        worker_req["media"] = media_paths

    if "score_readout" in payload and payload["score_readout"] is not None:
        sr = payload["score_readout"]
        if not isinstance(sr, str) or sr not in ALLOWED_SCORE_READOUT:
            raise AdapterError("invalid score_readout", 400)
        worker_req["score_readout"] = sr

    if "abstain_below" in payload and payload["abstain_below"] is not None:
        ab = payload["abstain_below"]
        if type(ab) not in (int, float) or not math.isfinite(ab) or not (0.0 < ab <= 1.0):
            raise AdapterError("abstain_below must be in (0, 1]", 400)
        worker_req["abstain_below"] = float(ab)

    if "set_size" in payload and payload["set_size"] is not None:
        ss = payload["set_size"]
        if type(ss) is not int or ss < 1:
            raise AdapterError("set_size must be an integer >= 1", 400)
        worker_req["set_size"] = ss

    return worker_req


def _classify_worker_error(message):
    if any(tok in message for tok in _CLIENT_ERROR_TOKENS):
        return 400
    return 500


class D1SubprocessWorker:
    """Persistent serialized worker driving `nano decide <model> --serve` over JSONL pipes."""

    def __init__(
        self,
        command,
        ready_timeout=READY_TIMEOUT,
        request_timeout=DEFAULT_REQUEST_TIMEOUT,
        popen_factory=None,
    ):
        self.command = list(command)
        self.ready_timeout = float(ready_timeout)
        self.request_timeout = float(request_timeout)
        self._popen_factory = popen_factory
        self._lock = threading.Lock()
        self._proc = None
        self._buf = bytearray()
        self._stderr_lock = threading.Lock()
        self._stderr_ring = bytearray()
        self._stderr_thread = None
        self._closed = False
        self.start_count = 0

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

    def _read_line_locked(self, deadline):
        proc = self._proc
        if proc is None or proc.stdout is None:
            raise _WorkerDeadError("d1 worker is not running")
        try:
            fd = proc.stdout.fileno()
        except (OSError, ValueError) as exc:
            raise _WorkerDeadError(f"d1 worker stdout closed: {exc}") from exc
        while True:
            nl = self._buf.find(b"\n")
            if nl >= 0:
                raw = bytes(self._buf[:nl])
                del self._buf[: nl + 1]
                return raw
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _WorkerTimeoutError("d1 worker timed out")
            try:
                readable, _, _ = select.select([fd], [], [], remaining)
            except InterruptedError:
                continue
            except (OSError, ValueError) as exc:
                raise _WorkerDeadError(f"d1 worker select failed: {exc}") from exc
            if not readable:
                raise _WorkerTimeoutError("d1 worker timed out")
            try:
                chunk = os.read(fd, 65536)
            except InterruptedError:
                continue
            except OSError as exc:
                raise _WorkerDeadError(f"d1 worker read failed: {exc}") from exc
            if not chunk:
                raise _WorkerDeadError("d1 worker exited before responding")
            self._buf.extend(chunk)

    def _write_line_locked(self, payload, deadline=None):
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise _WorkerDeadError("d1 worker is not running")
        data = (json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
        if len(data) > MAX_WORKER_LINE_BYTES:
            raise AdapterError("worker request line exceeds 16 MiB", 413)
        try:
            fd = proc.stdin.fileno()
        except (OSError, ValueError) as exc:
            raise _WorkerDeadError(f"d1 worker stdin closed: {exc}") from exc
        if deadline is None:
            deadline = time.monotonic() + self.request_timeout
        try:
            os.set_blocking(fd, False)
        except OSError as exc:
            raise _WorkerDeadError(f"d1 worker stdin non-blocking failed: {exc}") from exc
        view = memoryview(data)
        sent = 0
        while sent < len(data):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _WorkerTimeoutError("d1 worker write timed out")
            try:
                _, writable, _ = select.select([], [fd], [], remaining)
            except InterruptedError:
                continue
            except (OSError, ValueError) as exc:
                raise _WorkerDeadError(f"d1 worker stdin select failed: {exc}") from exc
            if not writable:
                raise _WorkerTimeoutError("d1 worker write timed out")
            try:
                n = os.write(fd, view[sent:])
            except (BlockingIOError, InterruptedError):
                continue
            except (BrokenPipeError, OSError) as exc:
                raise _WorkerDeadError(f"d1 worker write failed: {exc}") from exc
            if n <= 0:
                raise _WorkerDeadError("d1 worker write returned 0 bytes")
            sent += n

    def _stop_locked(self, graceful=True):
        proc = self._proc
        stderr_thread = self._stderr_thread
        self._proc = None
        self._stderr_thread = None
        self._buf.clear()
        if proc is None:
            return
        if graceful and proc.poll() is None and proc.stdin is not None:
            try:
                self._proc = proc
                self._write_line_locked({"cmd": "quit"}, deadline=time.monotonic() + 2.0)
            except (_WorkerDeadError, _WorkerTimeoutError):
                pass
            finally:
                self._proc = None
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
        if self._closed:
            raise AdapterError("d1 worker is closed", 503)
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
        self._proc = proc
        if proc.stderr is not None:
            t = threading.Thread(target=self._drain_stderr, args=(proc.stderr,), daemon=True)
            self._stderr_thread = t
            t.start()
        deadline = time.monotonic() + self.ready_timeout
        try:
            raw = self._read_line_locked(deadline)
            obj = json.loads(raw.decode("utf-8"))
        except (_WorkerDeadError, _WorkerTimeoutError, ValueError, UnicodeError) as exc:
            tail = self._stderr_tail()
            self._stop_locked(graceful=False)
            detail = f"{exc} (stderr: {tail})" if tail else str(exc)
            raise RuntimeError(f"d1 worker failed to become ready: {detail}") from exc
        if not isinstance(obj, dict):
            self._stop_locked(graceful=False)
            raise RuntimeError("d1 worker emitted invalid ready line")
        if "error" in obj and obj["error"] is not None:
            msg = str(obj["error"])
            self._stop_locked(graceful=False)
            raise RuntimeError(f"d1 worker failed during startup: {msg}")
        self.start_count += 1
        return obj

    def start(self):
        with self._lock:
            return self._start_locked()

    def request(self, payload):
        with self._lock:
            if self._closed:
                raise AdapterError("d1 worker is closed", 503)
            if self._proc is None or self._proc.poll() is not None:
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
                raise AdapterError("d1 worker request timed out", 504)
            except _WorkerDeadError as exc:
                self._stop_locked(graceful=False)
                raise AdapterError(str(exc), 502) from exc
            try:
                obj = json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeError) as exc:
                self._stop_locked(graceful=False)
                raise AdapterError("d1 worker returned invalid JSON", 502) from exc
            if not isinstance(obj, dict):
                self._stop_locked(graceful=False)
                raise AdapterError("d1 worker returned non-object response", 502)
            if "error" in obj and obj["error"] is not None:
                err_msg = str(obj["error"])
                status = _classify_worker_error(err_msg)
                if obj.get("fatal"):
                    self._stop_locked(graceful=False)
                raise AdapterError(err_msg, status)
            if not isinstance(obj.get("answers"), dict):
                raise AdapterError("d1 worker response missing answers object", 502)
            return obj

    def close(self):
        with self._lock:
            self._closed = True
            self._stop_locked(graceful=True)


class D1Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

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

    def _read_json_body(self):
        if self.headers.get("Transfer-Encoding"):
            raise AdapterError("Transfer-Encoding is not supported", 400)
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1:
            raise AdapterError("one Content-Length header is required", 400)
        try:
            length = int(lengths[0])
        except ValueError:
            raise AdapterError("invalid Content-Length", 400)
        if length > self.server.max_body:
            raise AdapterError("request body exceeds limit", 413)
        if length <= 0:
            raise AdapterError("request body must not be empty", 400)
        data = self.rfile.read(length)
        if len(data) != length:
            raise AdapterError("incomplete request body", 400)

        def _reject_constant(token):
            raise ValueError(f"invalid JSON constant: {token}")

        try:
            payload = json.loads(data.decode("utf-8"), parse_constant=_reject_constant)
        except (ValueError, UnicodeError):
            raise AdapterError("invalid JSON request", 400)
        if not isinstance(payload, dict):
            raise AdapterError("request payload must be a JSON object", 400)
        return payload

    def do_GET(self):
        if self.path == "/health":
            self._json_response(
                200,
                {
                    "status": "listening",
                    "model": self.server.model_id,
                    "context_length": self.server.context_length,
                    "attention": self.server.attention,
                    "prefix_cache": self.server.prefix_cache,
                },
            )
            return
        if self.path.startswith("/v1/"):
            if not self._authenticated():
                self._error_response(401, "unauthorized")
                return
            if self.path == "/v1/models":
                self._json_response(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": alias,
                                "object": "model",
                                "owned_by": "nanoattention",
                                "context_length": self.server.context_length,
                            }
                            for alias in self.server.model_aliases
                        ],
                    },
                )
                return
        self._error_response(404, "not found")

    def do_POST(self):
        if self.path.startswith("/v1/") and not self._authenticated():
            self._error_response(401, "unauthorized")
            return
        if self.path not in ("/v1/systemone", "/v1/decide"):
            self._error_response(404, "not found")
            return
        temp_files = []
        try:
            payload = self._read_json_body()
            worker_req = prepare_worker_request(payload, temp_files)
            t0 = time.perf_counter()
            worker_resp = self.server.worker.request(worker_req)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            raw_usage = worker_resp.get("usage") if isinstance(worker_resp.get("usage"), dict) else {}
            in_tok = raw_usage.get("input_tokens", 0)
            if type(in_tok) is not int or in_tok < 0:
                in_tok = 0
            raw_lat = worker_resp.get("latency_ms")
            if type(raw_lat) in (int, float) and math.isfinite(raw_lat) and raw_lat >= 0:
                latency_ms = float(raw_lat)
            else:
                latency_ms = wall_ms
            self._json_response(
                200,
                {
                    "id": "sys1-" + uuid.uuid4().hex,
                    "model": self.server.model_id,
                    "answers": worker_resp["answers"],
                    "usage": {"input_tokens": in_tok, "output_tokens": 0},
                    "latency_ms": round(latency_ms, 3),
                },
            )
        except AdapterError as exc:
            self._error_response(exc.status, str(exc))
        except Exception:
            self._error_response(500, "internal server error")
        finally:
            cleanup_temp_files(temp_files)


class D1AdapterServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        address,
        worker,
        api_key,
        *,
        model_id="d1-2B-MLX-4bit",
        model_aliases=("d1-2B-MLX-4bit", "d1-2b", "d1"),
        context_length=DEFAULT_CONTEXT,
        attention=None,
        prefix_cache=True,
        max_body=MAX_BODY,
    ):
        self.worker = worker
        self.api_key = api_key
        self.model_id = model_id
        self.model_aliases = tuple(model_aliases)
        self.context_length = int(context_length)
        self.attention = attention
        self.prefix_cache = bool(prefix_cache)
        self.max_body = int(max_body)
        self.address_family = socket.AF_INET6 if ":" in address[0] else socket.AF_INET
        super().__init__(address, D1Handler)


# ---- Pure CPU offline self-test (pipe-backed mock worker, zero GPU) ----

class _PipeMockPopen:
    """In-process pipe-backed mock worker exercising real os.pipe/select/stderr paths."""

    def __init__(self, handler_fn, stderr_banner=b"mock stderr ready\n"):
        in_r, in_w = os.pipe()
        out_r, out_w = os.pipe()
        err_r, err_w = os.pipe()
        self._in_r = in_r
        self._out_w = out_w
        self._err_w = err_w
        self._handler_fn = handler_fn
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
                self._write_fd(self._out_w, b'{"event":"ready"}\n')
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
                        self._rc = 0
                        return
                    resp = self._handler_fn(req)
                    if resp is None:
                        # Simulate sudden worker crash (EOF).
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

    assert DEFAULT_CONTEXT == 4096
    # 2. Command builder & model aliases.
    cmd = build_native_command(
        "/bin/nano", "/models/d1-2B-MLX-4bit", 8192, attention="state", no_prefix_cache=True, knobs="d1"
    )
    assert cmd == [
        "/bin/nano", "decide", "/models/d1-2B-MLX-4bit", "--serve",
        "--context", "8192", "--attention", "state", "--no-prefix-cache", "--knobs", "d1",
    ]
    aliases = derive_model_aliases("/models/d1-2B-MLX-4bit")
    assert aliases == ("d1-2B-MLX-4bit", "d1-2b", "d1")

    # 3. Partial media failure cleanup check.
    staged = []
    orig_write = _write_temp_image

    def tracking_write(raw_bytes, ext, tf):
        p = orig_write(raw_bytes, ext, tf)
        staged.append(p)
        return p

    png_bytes = b"\x89PNG\r\n\x1a\nMOCKPNG"
    jpg_bytes = b"\xff\xd8\xff\xe0MOCKJPG"
    webp_bytes = b"RIFF\x00\x00\x00\x00WEBPMOCK"
    png_b64 = base64.b64encode(png_bytes).decode("ascii")
    jpg_b64 = base64.b64encode(jpg_bytes).decode("ascii")
    webp_b64 = base64.b64encode(webp_bytes).decode("ascii")

    partial_files = []
    globals()["_write_temp_image"] = tracking_write
    try:
        try:
            prepare_worker_request(
                {
                    "questions": {"q": {"type": "noul", "instructions": "ok?"}},
                    "images": [f"data:image/png;base64,{png_b64}", "https://evil.example/a.png"],
                },
                partial_files,
            )
        except AdapterError as exc:
            assert exc.status == 400
        else:
            raise AssertionError("expected 400 for non-data URI")
        assert len(partial_files) == 1
        cleanup_temp_files(partial_files)
        assert not os.path.exists(partial_files[0])
    finally:
        globals()["_write_temp_image"] = orig_write

    # 4. Live HTTP server with pipe-backed mock worker.
    seen_requests = []
    seen_media = []
    mode = {"action": "ok"}

    def mock_handle(req):
        seen_requests.append(copy.deepcopy(req))
        for p in req.get("media") or []:
            seen_media.append((p, Path(p).read_bytes()))
        act = mode["action"]
        if act == "bad_req":
            return {"error": "BadRequest: invalid question"}
        if act == "seq_exceeds":
            return {"error": "SequenceExceedsBatch: too long"}
        if act == "internal_err":
            return {"error": "InternalFailure: boom"}
        if act == "fatal_err":
            mode["action"] = "ok"
            return {"error": "GpuBoom", "fatal": True}
        if act == "crash":
            mode["action"] = "ok"
            return None
        answers = {}
        for qid, q in req["questions"].items():
            if q["type"] == "noul":
                answers[qid] = {"type": "noul", "noul": 0.9}
            elif q["type"] == "choice":
                answers[qid] = {"type": "choice", "choice": "a", "confidence": 0.8, "probabilities": {"a": 0.8, "b": 0.2}}
            elif q["type"] == "score":
                answers[qid] = {"type": "score", "score": 2.0, "confidence": 0.7, "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7}}
        return {"answers": answers, "usage": {"input_tokens": 42, "output_tokens": 0}, "latency_ms": 12.5}

    worker = D1SubprocessWorker(
        cmd,
        ready_timeout=5.0,
        request_timeout=5.0,
        popen_factory=lambda _cmd: _PipeMockPopen(mock_handle),
    )
    api_key = "test-secret"
    server = D1AdapterServer(
        ("127.0.0.1", 0),
        worker,
        api_key,
        model_id=aliases[0],
        model_aliases=aliases,
        context_length=8192,
        attention="state",
        prefix_cache=False,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_port
    auth = {"Authorization": f"Bearer {api_key}"}

    try:
        # /health unauthenticated
        st, body = _http_call(port, "GET", "/health")
        assert st == 200 and body == {
            "status": "listening",
            "model": "d1-2B-MLX-4bit",
            "context_length": 8192,
            "attention": "state",
            "prefix_cache": False,
        }

        # /v1/models auth check
        st, _ = _http_call(port, "GET", "/v1/models")
        assert st == 401
        st, _ = _http_call(port, "GET", "/v1/models", headers={"Authorization": "Bearer wrong"})
        assert st == 401
        st, models = _http_call(port, "GET", "/v1/models", headers=auth)
        assert st == 200
        assert [m["id"] for m in models["data"]] == ["d1-2B-MLX-4bit", "d1-2b", "d1"]
        assert all(m["context_length"] == 8192 for m in models["data"])

        # /v1/systemone auth check
        st, _ = _http_call(
            port, "POST", "/v1/systemone",
            body={"questions": {"q": {"type": "noul", "instructions": "ok?"}}},
        )
        assert st == 401

        # noul / bool -> noul / choice / score wire contract
        st, res = _http_call(
            port,
            "POST",
            "/v1/systemone",
            headers=auth,
            body={
                "model": "d1-2B-MLX-4bit",
                "state": "ticket text",
                "score_readout": "mean",
                "abstain_below": 0.5,
                "set_size": 2,
                "questions": {
                    "q_noul": {"type": "noul", "instructions": "urgent?"},
                    "q_bool": {"type": "bool", "instructions": "safe?"},
                    "q_choice": {"type": "choice", "instructions": "pick", "criteria": {"a": "A", "b": "B"}},
                    "q_score": {"type": "score", "instructions": "rate", "criteria": ["low", "mid", "high"]},
                },
            },
        )
        assert st == 200
        assert res["id"].startswith("sys1-") and res["model"] == "d1-2B-MLX-4bit"
        assert res["usage"] == {"input_tokens": 42, "output_tokens": 0}
        assert res["latency_ms"] == 12.5
        assert res["answers"]["q_bool"] == {"type": "noul", "noul": 0.9}
        assert seen_requests[-1]["questions"]["q_bool"]["type"] == "noul"
        assert seen_requests[-1]["score_readout"] == "mean"
        assert seen_requests[-1]["abstain_below"] == 0.5
        assert seen_requests[-1]["set_size"] == 2
        assert worker.start_count == 1

        # Alias /v1/decide + assets PNG base64 + temp cleanup
        seen_media.clear()
        st, res = _http_call(
            port,
            "POST",
            "/v1/decide",
            headers=auth,
            body={
                "state": ["<image-1>", {"text": "check"}],
                "assets": {"<image-1>": {"type": "image", "format": "png", "data_base64": png_b64}},
                "questions": {"q": {"type": "noul", "instructions": "ok?"}},
            },
        )
        assert st == 200
        assert seen_requests[-1]["state"] == {"text": "check"}
        assert len(seen_media) == 1 and seen_media[0][0].endswith(".png") and seen_media[0][1] == png_bytes
        assert not os.path.exists(seen_media[0][0])

        # images data URI + temp cleanup
        seen_media.clear()
        st, res = _http_call(
            port,
            "POST",
            "/v1/systemone",
            headers=auth,
            body={
                "state": "desc",
                "images": [f"data:image/jpeg;base64,{jpg_b64}"],
                "questions": {"q": {"type": "noul", "instructions": "ok?"}},
            },
        )
        assert st == 200
        assert len(seen_media) == 1 and seen_media[0][0].endswith(".jpg") and seen_media[0][1] == jpg_bytes
        assert not os.path.exists(seen_media[0][0])

        # state-image-urls + temp cleanup
        seen_media.clear()
        st, res = _http_call(
            port,
            "POST",
            "/v1/systemone",
            headers=auth,
            body={
                "state": [
                    {"type": "image_url", "image_url": {"url": f"data:image/webp;base64,{webp_b64}"}},
                    "actual state",
                ],
                "questions": {"q": {"type": "noul", "instructions": "ok?"}},
            },
        )
        assert st == 200
        assert seen_requests[-1]["state"] == "actual state"
        assert len(seen_media) == 1 and seen_media[0][0].endswith(".webp") and seen_media[0][1] == webp_bytes
        assert not os.path.exists(seen_media[0][0])

        # Worker error does NOT restart healthy worker and STILL cleans up temp files.
        seen_media.clear()
        mode["action"] = "bad_req"
        st, err_body = _http_call(
            port,
            "POST",
            "/v1/systemone",
            headers=auth,
            body={
                "images": [f"data:image/png;base64,{png_b64}"],
                "questions": {"q": {"type": "noul", "instructions": "ok?"}},
            },
        )
        assert st == 400 and "BadRequest" in err_body["error"]["message"]
        assert worker.start_count == 1
        assert len(seen_media) == 1 and not os.path.exists(seen_media[0][0])

        mode["action"] = "seq_exceeds"
        st, err_body = _http_call(
            port,
            "POST",
            "/v1/systemone",
            headers=auth,
            body={"questions": {"q": {"type": "noul", "instructions": "ok?"}}},
        )
        assert st == 400 and "SequenceExceedsBatch" in err_body["error"]["message"]
        assert worker.start_count == 1

        mode["action"] = "internal_err"
        st, err_body = _http_call(
            port,
            "POST",
            "/v1/systemone",
            headers=auth,
            body={"questions": {"q": {"type": "noul", "instructions": "ok?"}}},
        )
        assert st == 500 and worker.start_count == 1

        # Serialized worker NDJSON line > 16 MiB returns 413 without killing healthy worker.
        mode["action"] = "ok"
        st, err_body = _http_call(
            port,
            "POST",
            "/v1/systemone",
            headers=auth,
            body={
                "state": "x" * (MAX_WORKER_LINE_BYTES + 16),
                "questions": {"q": {"type": "noul", "instructions": "ok?"}},
            },
        )
        assert st == 413 and worker.start_count == 1

        # Security/validation rejections
        mode["action"] = "ok"
        for bad_payload in (
            {"media": ["/etc/passwd"], "questions": {"q": {"type": "noul", "instructions": "x"}}},
            {"images": ["file:///etc/passwd"], "questions": {"q": {"type": "noul", "instructions": "x"}}},
            {"images": ["data:image/svg+xml;base64," + png_b64], "questions": {"q": {"type": "noul", "instructions": "x"}}},
            {"images": ["data:image/png;base64,!!!"], "questions": {"q": {"type": "noul", "instructions": "x"}}},
            {"state": [{"type": "image_url", "image_url": {"url": "http://127.0.0.1/x.png"}}, "s"], "questions": {"q": {"type": "noul", "instructions": "x"}}},
        ):
            st, _ = _http_call(port, "POST", "/v1/systemone", headers=auth, body=bad_payload)
            assert st == 400, f"expected 400 for {bad_payload!r}, got {st}"

        st, _ = _http_call(port, "POST", "/v1/systemone", headers=auth, raw_body=b"{bad json")
        assert st == 400
        st, _ = _http_call(
            port,
            "POST",
            "/v1/systemone",
            headers=dict(auth, **{"Transfer-Encoding": "chunked"}),
            raw_body=b"0\r\n\r\n",
        )
        assert st == 400

        # Worker crash (EOF) fails loudly and auto-restarts on the next request.
        mode["action"] = "crash"
        st, _ = _http_call(
            port,
            "POST",
            "/v1/systemone",
            headers=auth,
            body={"questions": {"q": {"type": "noul", "instructions": "ok?"}}},
        )
        assert st == 502 and worker.start_count == 1

        st, res = _http_call(
            port,
            "POST",
            "/v1/systemone",
            headers=auth,
            body={"questions": {"q": {"type": "noul", "instructions": "ok?"}}},
        )
        assert st == 200 and worker.start_count == 2 and res["answers"]["q"]["noul"] == 0.9

        # Fatal worker error tears down worker immediately and next request spawns a fresh one.
        mode["action"] = "fatal_err"
        st, err_body = _http_call(
            port,
            "POST",
            "/v1/systemone",
            headers=auth,
            body={"questions": {"q": {"type": "noul", "instructions": "ok?"}}},
        )
        assert st == 500 and "GpuBoom" in err_body["error"]["message"]
        assert worker._proc is None and worker.start_count == 2

        st, res = _http_call(
            port,
            "POST",
            "/v1/systemone",
            headers=auth,
            body={"questions": {"q": {"type": "noul", "instructions": "ok?"}}},
        )
        assert st == 200 and worker.start_count == 3 and res["answers"]["q"]["noul"] == 0.9
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        worker.close()

    print(
        "SELF-TEST PASS: auth (loopback/fail-closed/401/200), /health, /v1/models, "
        "/v1/systemone & /v1/decide, assets/images/state-image-urls cleanup, "
        "worker error propagation, EOF auto-restart"
    )
    return 0


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", type=Path, help="d1 checkpoint directory")
    ap.add_argument(
        "--binary",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "zig-out/bin/nano",
        help="path to nano binary (default: zig-out/bin/nano)",
    )
    ap.add_argument("--host", default="127.0.0.1", help="bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8081, help="bind port (default: 8081)")
    ap.add_argument("--context", type=int, default=DEFAULT_CONTEXT, help="context length (default: 8192)")
    ap.add_argument(
        "--attention",
        choices=ALLOWED_ATTENTION,
        default=None,
        help="optional d1 attention mode override",
    )
    ap.add_argument("--no-prefix-cache", action="store_true", help="disable d1 prefix cache")
    ap.add_argument("--knobs", default=None, help="optional nano knob preset or JSON file")
    ap.add_argument("--timeout", type=float, default=DEFAULT_REQUEST_TIMEOUT, help="request timeout seconds (default: 120.0)")
    ap.add_argument("--self-test", action="store_true", help="run offline pipe-mocked self-test")
    args = ap.parse_args()

    if args.self_test:
        raise SystemExit(self_test())

    try:
        api_key = resolve_api_key(args.host)
    except ValueError as exc:
        print(f"d1_adapter: {exc}", file=sys.stderr)
        raise SystemExit(2)

    if args.model is None:
        ap.error("--model CHECKPOINT is required unless --self-test is passed")
    if not (0 <= args.port <= 65535):
        ap.error("--port must be in 0..65535")
    if args.context <= 0:
        ap.error("--context must be > 0")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        ap.error("--timeout must be finite and > 0")

    ckpt = args.model.resolve()
    aliases = derive_model_aliases(ckpt)
    cmd = build_native_command(
        args.binary.resolve(),
        ckpt,
        args.context,
        attention=args.attention,
        no_prefix_cache=args.no_prefix_cache,
        knobs=args.knobs,
    )
    worker = D1SubprocessWorker(cmd, ready_timeout=READY_TIMEOUT, request_timeout=args.timeout)
    worker.start()

    server = D1AdapterServer(
        (args.host, args.port),
        worker,
        api_key,
        model_id=aliases[0],
        model_aliases=aliases,
        context_length=args.context,
        attention=args.attention,
        prefix_cache=not args.no_prefix_cache,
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
                "context_length": args.context,
                "attention": args.attention,
                "prefix_cache": not args.no_prefix_cache,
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
