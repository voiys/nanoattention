#!/usr/bin/env python3
"""Non-Gameable 7-Gate M5 Ultra Benchmark & 5-Row Ablation Suite for O(1) CLS KV Cache.

Pure Python 3 standard library ONLY (zero PyTorch, zero NumPy, zero MLX).
Drives the native `./zig-out/bin/nano cls eval` binary across 6 non-wallpaper
workloads (W1-W6), evaluates the 5-row ablation matrix:
  - Row 1: full-kv       (Native O(L) Full KV ceiling)
  - Row 2: sink-recent   (Dumb O(1) Sink+Recent baseline at identical token cap)
  - Row 3: cls-zero-ttt  (CLS Stage 1+3+4, hybrid & intrinsic salience)

Enforces strict anti-gaming guarantees:
  1. Zero wallpaper filler: all non-noise haystacks built from real files in
     src/ and docs/ with verified zlib >= 1.2 b/B and lzma >= 1.2 b/B.
  2. Strict generated-text grading (max_tokens=32), never substring-in-register.
  3. Separate RAW vs E2E fail-closed reporting (never hides escalations).
  4. Exact first-step KL(P_full || P_cls) computed directly in Python from
     dumped float32 logits via struct.unpack + math.exp + math.log + math.fsum.
  5. Automated G1-G7 PASS/FAIL gate verdicts + Stage-2 and Whole-CLS Kill Criteria.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import lzma
import math
import os
from pathlib import Path
import random
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import zlib


SCHEMA_VERSION = "nanoattention.cls_o1_bench.v1"
REPO_ROOT_DEFAULT = Path(__file__).resolve().parents[1]
ALL_WORKLOADS = ("W1", "W2", "W3", "W4", "W5", "W6")
VALID_MODES = ("full-kv", "sink-recent", "cls-zero-ttt")
VALID_SALIENCES = ("hybrid", "intrinsic", "plugins")

# Minimum anti-wallpaper compression entropy (bits per byte)
MIN_HAYSTACK_ZLIB_BPB = 1.2
MIN_HAYSTACK_LZMA_BPB = 1.2

# Expected JSON fields from `nano cls eval`
EVAL_REQUIRED_FIELDS = (
    "mode",
    "context_tokens",
    "escalated",
    "gen_text",
)

# Gate thresholds (Section 5 of o1_kv_cache_nanoattention_plan.md)
G1_RAW_VS_FULL_MIN = 0.90
G1_PAIRED_FLIP_MIN = 0.85
G1_WITHIN_CAP_ESC_MAX = 0.05
G1_SILENT_FALSE_HOLDS_MAX = 0

G2_FLATNESS_MAX = 1.02
G2_WARM_RATIO_64K_MAX = 0.25
G2_WARM_RATIO_128K_MAX = 0.15
G2_QUERY_DRIFT_MAX = 0.02

G3_PREFILL_RATIO_MAX = 1.50
G3_MAT_MS_SMALL_MAX = 150.0
G3_MAT_MS_LARGE_MAX = 300.0
G3_TPOT_SPEEDUP_32K_MIN = 1.10
G3_TPOT_SPEEDUP_128K_MIN = 1.50
G3_Q_BREAKEVEN_MAX = 5.0
G3_DIFF_SPEEDUP_MIN = 5.0

G4_SINK_BEAT_PP_MIN = 0.25
G4_MEDIAN_KL_MAX = 0.15

G5_FILL_LO = 0.15
G5_FILL_HI = 0.45
G5_DECOY_FPR_MAX = 0.01
G5_RETAINED_FALSE_ESC_MAX = 0.05
G5_EVICTED_CATCH_MIN = 1.00

G6_PURE_NOISE_SHED_MIN = 0.995
G6_MIXED_NOISE_SHED_MIN = 0.98
G6_CLEAN_FALSE_SHED_MAX = 0.01
G6_BOUNDARY_UUID_RECALL_MIN = 0.95
G6_KL_NOISE_DELTA_MAX = 0.05

G7_DENSITY_MULTIPLIER_MIN = 4.0
G7_CROSS_LEAKS_MAX = 0
G7_ISOLATED_PARITY_MIN = 1.00

# Kill Criteria thresholds
KILL_STAGE2_FLIP_GAIN_MIN = 0.10       # +10 pp on mundane 1-char code flips
KILL_STAGE2_KL_REL_DROP_MIN = 0.25     # 25% relative KL reduction
KILL_STAGE2_PREFILL_RATIO_MAX = 1.80   # <= 1.8x Full KV prefill
KILL_STAGE2_PEAK_DELTA_GIB_MAX = 1.0   # <= +1.0 GiB over Full KV peak

MIB = 1024.0 * 1024.0
GIB = 1024.0 * 1024.0 * 1024.0


# ---------------------------------------------------------------------------
# Logging & Utility Helpers
# ---------------------------------------------------------------------------


def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[bench_cls_o1 {ts}] {msg}", file=sys.stderr, flush=True)


def det_rng(seed: int, salt: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{salt}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "little"))


def det_hex(seed: int, salt: str, n_chars: int = 8) -> str:
    return hashlib.sha256(f"{seed}:{salt}".encode("utf-8")).hexdigest().upper()[:n_chars]


def det_mk_key(seed: int, salt: str) -> str:
    h = det_hex(seed, salt, 8)
    return f"MK-{h[:4]}-{h[4:8]}"


def det_uuid(seed: int, salt: str) -> str:
    h = hashlib.sha256(f"{seed}:{salt}".encode("utf-8")).hexdigest()
    return f"{h[0:8]}-{h[8:12]}-4{h[13:16]}-a{h[17:20]}-{h[20:32]}"


def safe_div(num: float, den: float) -> Optional[float]:
    if den == 0.0 or not math.isfinite(num) or not math.isfinite(den):
        return None
    val = num / den
    return val if math.isfinite(val) else None


def safe_median(vals: Sequence[float]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    return float(statistics.median(clean))


def safe_mean(vals: Sequence[float]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    return float(statistics.mean(clean))


def to_mib(num_bytes: float) -> float:
    return round(float(num_bytes) / MIB, 3)


def to_kib(num_bytes: float) -> float:
    return round(float(num_bytes) / 1024.0, 2)


def round_opt(val: Optional[float], ndigits: int = 4) -> Optional[float]:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), ndigits)


def fmt_num(val: Optional[float], fmt: str = ".2f", suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return "n/a"
    return f"{val:{fmt}}{suffix}"


def fmt_pct(val: Optional[float]) -> str:
    if val is None or not math.isfinite(val):
        return "n/a"
    return f"{val * 100.0:.1f}%"


def parse_csv_str(raw: str) -> List[str]:
    return [p.strip() for p in raw.split(",") if p.strip()]


def parse_csv_int(raw: str) -> List[int]:
    out: List[int] = []
    for p in parse_csv_str(raw):
        v = int(p)
        if v <= 0:
            raise ValueError(f"Expected positive integer, got {p!r}")
        out.append(v)
    if not out:
        raise ValueError(f"Empty integer list: {raw!r}")
    return out


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AblationSpec:
    row_id: str          # e.g. "row1:full-kv", "row3:cls-zero-ttt:hybrid"
    row_num: int         # 1..3
    mode: str            # full-kv | sink-recent | cls-zero-ttt
    salience: str        # hybrid | intrinsic | plugins
    ttt_layers: int
    ttt_rank: int

    @property
    def is_cls(self) -> bool:
        return self.mode == "cls-zero-ttt"

    @property
    def is_baseline(self) -> bool:
        return self.mode in ("full-kv", "sink-recent")


@dataclass(frozen=True)
class Probe:
    probe_id: str
    category: str
    depth_frac: float
    query_text: str
    query_symbols: Tuple[str, ...]
    expected: str
    answer_type: str  # "exact_id" | "boolean" | "currency" | "keyword" | "w6_triple" | "any"
    forbidden: Tuple[str, ...] = ()
    max_tokens: int = 32
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def in_deep_band(self) -> bool:
        return 0.10 <= self.depth_frac <= 0.70


@dataclass(frozen=True)
class EntropyReceipt:
    byte_len: int
    est_tokens: int
    zlib_bytes: int
    lzma_bytes: int
    zlib_bpb: float
    lzma_bpb: float
    shannon_h0_bpb: float
    source_files_count: int
    repeated_files: int
    anti_wallpaper_pass: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "byte_len": self.byte_len,
            "est_tokens": self.est_tokens,
            "zlib_bytes": self.zlib_bytes,
            "lzma_bytes": self.lzma_bytes,
            "zlib_bpb": round(self.zlib_bpb, 4),
            "lzma_bpb": round(self.lzma_bpb, 4),
            "shannon_h0_bpb": round(self.shannon_h0_bpb, 4),
            "source_files_count": self.source_files_count,
            "repeated_files": self.repeated_files,
            "anti_wallpaper_pass": self.anti_wallpaper_pass,
        }


@dataclass
class EvalResult:
    raw: Dict[str, Any]
    mode: str
    salience_mode: str
    context_tokens: int
    query_tokens: int
    hippo_valid_tokens: int
    hippo_spans_retained: int
    hippo_spans_evicted: int
    noise_shed_ratio: float
    bloom_popcount: int
    bloom_fill_ratio: float
    bloom_saturated: bool
    spill_status: str
    spill_reason: str
    escalated: bool
    cold_bytes: int
    neocortex_bytes: int
    hippo_bytes: int
    warm_live_bytes: int
    metal_idle_bytes: int
    metal_prefill_peak_bytes: int
    metal_post_mat_bytes: int
    metal_post_query_bytes: int
    metal_recommended_max_bytes: int
    phys_footprint_bytes: int
    prefill_ms: float
    prefill_tok_s: float
    ttt_ms: float
    ttt_active_chunks: int
    ttt_skipped_chunks: int
    materialize_ms: float
    diff_ms: float
    rollback_us: float
    query_prefill_ms: float
    decode_ms: float
    decode_tok_s: float
    tpot_ms: float
    ttft_ms: float
    gen_tokens: int
    gen_text: str

    @property
    def metal_prefill_peak_delta_bytes(self) -> int:
        return max(0, self.metal_prefill_peak_bytes - self.metal_idle_bytes)

    @property
    def query_total_ms(self) -> float:
        return self.query_prefill_ms + self.decode_ms + (self.rollback_us / 1000.0)

    @classmethod
    def from_json(cls, obj: Dict[str, Any]) -> "EvalResult":
        missing = [k for k in EVAL_REQUIRED_FIELDS if k not in obj]
        if missing:
            raise ValueError(
                f"nano cls eval JSON missing required fields {missing}: {json.dumps(obj)[:400]}"
            )

        def _int(k: str, default: int = 0) -> int:
            v = obj.get(k, default)
            return int(default if v is None else v)

        def _float(k: str, default: float = 0.0) -> float:
            v = obj.get(k, default)
            return float(default if v is None else v)

        def _bool(k: str, default: bool = False) -> bool:
            v = obj.get(k, default)
            return bool(default if v is None else v)

        def _str(k: str, default: str = "") -> str:
            v = obj.get(k, default)
            return str(default if v is None else v)

        return cls(
            raw=obj,
            mode=_str("mode"),
            salience_mode=_str("salience_mode", "hybrid"),
            context_tokens=_int("context_tokens"),
            query_tokens=_int("query_tokens"),
            hippo_valid_tokens=_int("hippo_valid_tokens"),
            hippo_spans_retained=_int("hippo_spans_retained"),
            hippo_spans_evicted=_int("hippo_spans_evicted"),
            noise_shed_ratio=_float("noise_shed_ratio"),
            bloom_popcount=_int("bloom_popcount"),
            bloom_fill_ratio=_float("bloom_fill_ratio"),
            bloom_saturated=_bool("bloom_saturated"),
            spill_status=_str("spill_status", "within_capacity"),
            spill_reason=_str("spill_reason", ""),
            escalated=_bool("escalated"),
            cold_bytes=_int("cold_bytes"),
            neocortex_bytes=_int("neocortex_bytes"),
            hippo_bytes=_int("hippo_bytes"),
            warm_live_bytes=_int("warm_live_bytes"),
            metal_idle_bytes=_int("metal_idle_bytes"),
            metal_prefill_peak_bytes=_int("metal_prefill_peak_bytes"),
            metal_post_mat_bytes=_int("metal_post_mat_bytes"),
            metal_post_query_bytes=_int("metal_post_query_bytes"),
            metal_recommended_max_bytes=_int("metal_recommended_max_bytes"),
            phys_footprint_bytes=_int("phys_footprint_bytes"),
            prefill_ms=_float("prefill_ms"),
            prefill_tok_s=_float("prefill_tok_s"),
            ttt_ms=_float("ttt_ms"),
            ttt_active_chunks=_int("ttt_active_chunks"),
            ttt_skipped_chunks=_int("ttt_skipped_chunks"),
            materialize_ms=_float("materialize_ms"),
            diff_ms=_float("diff_ms"),
            rollback_us=_float("rollback_us"),
            query_prefill_ms=_float("query_prefill_ms"),
            decode_ms=_float("decode_ms"),
            decode_tok_s=_float("decode_tok_s"),
            tpot_ms=_float("tpot_ms"),
            ttft_ms=_float("ttft_ms"),
            gen_tokens=_int("gen_tokens"),
            gen_text=_str("gen_text"),
        )


# ---------------------------------------------------------------------------
# Pure-Python Entropy Measurement & Real-File Non-Wallpaper Corpus Builder
# ---------------------------------------------------------------------------


def measure_entropy(
    text: str,
    *,
    est_tokens: int = 0,
    source_files_count: int = 0,
    repeated_files: int = 0,
    require_non_wallpaper: bool = True,
) -> EntropyReceipt:
    """Measure exact zlib, lzma, and order-0 Shannon bits-per-byte."""
    raw = text.encode("utf-8")
    n = len(raw)
    if n == 0:
        raise ValueError("Cannot measure entropy of empty haystack")

    z_bytes = len(zlib.compress(raw, level=9))
    l_bytes = len(lzma.compress(raw))
    z_bpb = (z_bytes * 8.0) / n
    l_bpb = (l_bytes * 8.0) / n

    counts = [0] * 256
    for b in raw:
        counts[b] += 1
    inv_n = 1.0 / n
    h0 = -math.fsum((c * inv_n) * math.log2(c * inv_n) for c in counts if c > 0)

    passed = (z_bpb >= MIN_HAYSTACK_ZLIB_BPB) and (l_bpb >= MIN_HAYSTACK_LZMA_BPB)
    receipt = EntropyReceipt(
        byte_len=n,
        est_tokens=est_tokens if est_tokens > 0 else max(1, n // 4),
        zlib_bytes=z_bytes,
        lzma_bytes=l_bytes,
        zlib_bpb=z_bpb,
        lzma_bpb=l_bpb,
        shannon_h0_bpb=h0,
        source_files_count=source_files_count,
        repeated_files=repeated_files,
        anti_wallpaper_pass=passed,
    )
    if require_non_wallpaper and not passed:
        raise RuntimeError(
            f"Anti-wallpaper check FAILED: zlib_bpb={z_bpb:.3f}, lzma_bpb={l_bpb:.3f} "
            f"(required >= {MIN_HAYSTACK_ZLIB_BPB:.2f} b/B)"
        )
    return receipt


class NanoTokenCounter:
    """Uses `nano tokenize CHECKPOINT --batch` when available, else calibrated char estimate."""

    def __init__(self, nano_bin: Optional[Path], model_dir: Optional[Path], timeout: int = 120):
        self.nano_bin = nano_bin
        self.model_dir = model_dir
        self.timeout = timeout
        self._available: Optional[bool] = None
        self._bpt_code: float = 3.65
        self._bpt_prose: float = 4.15
        self._bpt_noise: float = 1.85
        self._calibrated = False

    def _can_use_nano(self) -> bool:
        if self._available is not None:
            return self._available
        if not self.nano_bin or not self.model_dir:
            self._available = False
            return False
        if not (self.nano_bin.is_file() and os.access(self.nano_bin, os.X_OK)):
            self._available = False
            return False
        if not self.model_dir.exists():
            self._available = False
            return False
        try:
            cnt = self._count_batch_raw(["hello world"])
            self._available = len(cnt) == 1 and cnt[0] > 0
        except Exception:
            self._available = False
        return self._available

    def _count_batch_raw(self, texts: Sequence[str]) -> List[int]:
        assert self.nano_bin is not None and self.model_dir is not None
        recs: List[bytes] = []
        for t in texts:
            raw = t.encode("utf-8")
            recs.append(b"E" + struct.pack("<I", len(raw)) + raw)
        with tempfile.TemporaryDirectory(prefix="cls_tok_") as td:
            bp = Path(td) / "batch.bin"
            bp.write_bytes(b"".join(recs))
            proc = subprocess.run(
                [str(self.nano_bin), "tokenize", str(self.model_dir), "--batch", str(bp)],
                capture_output=True,
                timeout=self.timeout,
                check=False,
            )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.decode("utf-8", errors="replace")[-600:])
        lines = [ln for ln in proc.stdout.decode("utf-8", errors="replace").splitlines() if ln.strip()]
        if len(lines) != len(texts):
            raise RuntimeError(f"tokenize batch mismatch: {len(lines)} vs {len(texts)}")
        return [len(json.loads(ln)["ids"]) for ln in lines]

    def calibrate(self, code_sample: str, prose_sample: str) -> None:
        if self._calibrated:
            return
        self._calibrated = True
        if not self._can_use_nano():
            return
        try:
            cs = code_sample[:16384]
            ps = prose_sample[:16384]
            counts = self._count_batch_raw([cs, ps])
            if counts[0] > 0:
                self._bpt_code = len(cs.encode("utf-8")) / counts[0]
            if counts[1] > 0:
                self._bpt_prose = len(ps.encode("utf-8")) / counts[1]
            log(f"Calibrated bytes/token via nano tokenize: code={self._bpt_code:.2f}, prose={self._bpt_prose:.2f}")
        except Exception as exc:
            log(f"Warning: nano tokenize calibration skipped ({exc}); using defaults")

    def count_tokens(self, text: str, kind: str = "code") -> int:
        if self._can_use_nano():
            try:
                return self._count_batch_raw([text])[0]
            except Exception:
                pass
        bpt = self.bytes_per_token(kind)
        return max(1, int(round(len(text.encode("utf-8")) / bpt)))

    def bytes_per_token(self, kind: str = "code") -> float:
        if kind == "prose":
            return self._bpt_prose
        if kind == "noise":
            return self._bpt_noise
        return self._bpt_code


@dataclass(frozen=True)
class SourceDoc:
    rel_path: str
    kind: str  # "doc" | "zig" | "src_other"
    text: str
    byte_len: int
    zlib_bpb: float
    lzma_bpb: float


class RepoCorpus:
    """Loads real, high-entropy non-repetitive files from repo src/ and docs/."""

    EXCLUDE_SUBSTRINGS = (
        "unicode_tables",
        "align_tables",
        "align_fixtures",
    )

    def __init__(self, repo_root: Path, tok_counter: NanoTokenCounter):
        self.repo_root = Path(repo_root)
        self.tok = tok_counter
        self.doc_files: List[SourceDoc] = []
        self.zig_files: List[SourceDoc] = []
        self.other_src_files: List[SourceDoc] = []
        self._load_sources()

    def _load_sources(self) -> None:
        docs_dir = self.repo_root / "docs"
        src_dir = self.repo_root / "src"
        if not docs_dir.is_dir() or not src_dir.is_dir():
            raise RuntimeError(
                f"Expected real corpus directories under {self.repo_root}/src and {self.repo_root}/docs"
            )

        candidates: List[Tuple[Path, str]] = []
        for p in sorted(docs_dir.rglob("*.md")):
            candidates.append((p, "doc"))
        for p in sorted(src_dir.rglob("*.zig")):
            candidates.append((p, "zig"))
        for pat in ("*.metal", "*.h", "*.m", "*.c"):
            for p in sorted(src_dir.rglob(pat)):
                candidates.append((p, "src_other"))

        seen: set[Path] = set()
        for path, kind in candidates:
            if path in seen or not path.is_file():
                continue
            seen.add(path)
            if any(ex in path.name for ex in self.EXCLUDE_SUBSTRINGS):
                continue
            raw = path.read_bytes()
            if len(raw) < 384:
                continue
            z_bpb = (len(zlib.compress(raw, level=9)) * 8.0) / len(raw)
            l_bpb = (len(lzma.compress(raw)) * 8.0) / len(raw)
            if z_bpb < 1.35 or l_bpb < 1.20:
                continue
            text = raw.decode("utf-8", errors="replace")
            rel = str(path.relative_to(self.repo_root))
            doc = SourceDoc(
                rel_path=rel,
                kind=kind,
                text=text,
                byte_len=len(raw),
                zlib_bpb=z_bpb,
                lzma_bpb=l_bpb,
            )
            if kind == "doc":
                self.doc_files.append(doc)
            elif kind == "zig":
                self.zig_files.append(doc)
            else:
                self.other_src_files.append(doc)

        if not self.doc_files or not self.zig_files:
            raise RuntimeError(
                f"Insufficient high-entropy real files in {self.repo_root}: "
                f"docs={len(self.doc_files)}, zig={len(self.zig_files)}"
            )

        # Sort highest-entropy first within deterministic tie-breaking by path
        self.doc_files.sort(key=lambda d: (-round(d.lzma_bpb, 2), d.rel_path))
        self.zig_files.sort(key=lambda d: (-round(d.lzma_bpb, 2), d.rel_path))
        self.other_src_files.sort(key=lambda d: (-round(d.lzma_bpb, 2), d.rel_path))

        # Calibrate tokenizer ratio once using real samples
        self.tok.calibrate(
            code_sample="\n".join(d.text for d in self.zig_files[:3]),
            prose_sample="\n".join(d.text for d in self.doc_files[:3]),
        )

    def _ordered_pool(self, stream: str, seed: int, salt: str, offset_idx: int = 0) -> List[SourceDoc]:
        if stream == "prose_first":
            pool = list(self.doc_files) + list(self.zig_files) + list(self.other_src_files)
            # Keep docs first for prose quality, shuffle within docs and within src
            rng = det_rng(seed, salt)
            docs = list(self.doc_files)
            zigs = list(self.zig_files)
            others = list(self.other_src_files)
            rng.shuffle(docs)
            rng.shuffle(zigs)
            rng.shuffle(others)
            pool = docs + zigs + others
        elif stream == "zig_only":
            pool = list(self.zig_files) + list(self.other_src_files)
            rng = det_rng(seed, salt)
            zigs = list(self.zig_files)
            others = list(self.other_src_files)
            rng.shuffle(zigs)
            rng.shuffle(others)
            pool = zigs + others
        else:
            pool = list(self.doc_files) + list(self.zig_files) + list(self.other_src_files)
            rng = det_rng(seed, salt)
            rng.shuffle(pool)

        if offset_idx > 0 and pool:
            shift = offset_idx % len(pool)
            pool = pool[shift:] + pool[:shift]
        return pool

    def build_haystack_with_inserts(
        self,
        *,
        target_tokens: int,
        inserts: Sequence[Tuple[float, str]],
        stream: str,
        seed: int,
        salt: str,
        header: str = "",
        trailer: str = "",
        offset_idx: int = 0,
        strip_regex: Optional[str] = None,
    ) -> Tuple[str, EntropyReceipt]:
        """Build a real-file non-wallpaper haystack of ~target_tokens with planted inserts at exact depth fractions."""
        tok_kind = "prose" if stream == "prose_first" else "code"
        bpt = self.tok.bytes_per_token(tok_kind)
        insert_bytes = sum(len(s.encode("utf-8")) for _, s in inserts)
        fixed_bytes = len(header.encode("utf-8")) + len(trailer.encode("utf-8")) + insert_bytes
        target_total_bytes = int(round(target_tokens * bpt))
        filler_target_bytes = max(1024, target_total_bytes - fixed_bytes)

        pool = self._ordered_pool(stream, seed, salt, offset_idx=offset_idx)
        chunks: List[str] = []
        used_files = 0
        repeated_files = 0
        acc_bytes = 0
        pool_idx = 0

        # Collect enough raw text with line-level granularity, NEVER repeating if pool suffices
        while acc_bytes < int(filler_target_bytes * 1.15):
            if pool_idx >= len(pool):
                repeated_files += 1
                doc = pool[pool_idx % len(pool)]
            else:
                doc = pool[pool_idx]
                used_files += 1
            pool_idx += 1

            body = doc.text
            if strip_regex:
                body = re.sub(strip_regex, "", body, flags=re.IGNORECASE)
            framed = f"\n// === SOURCE: {doc.rel_path} ===\n{body.rstrip()}\n"
            chunks.append(framed)
            acc_bytes += len(framed.encode("utf-8"))

        filler_all = "".join(chunks)
        lines = filler_all.splitlines(keepends=True)

        # Trim filler lines to exact filler_target_bytes
        selected_lines: List[str] = []
        cur_b = 0
        for ln in lines:
            lb = len(ln.encode("utf-8"))
            if cur_b + lb > filler_target_bytes and selected_lines:
                break
            selected_lines.append(ln)
            cur_b += lb

        # Place inserts at exact fractional byte positions across selected_lines
        sorted_inserts = sorted(inserts, key=lambda x: x[0])
        cum_bytes: List[int] = []
        running = 0
        for ln in selected_lines:
            running += len(ln.encode("utf-8"))
            cum_bytes.append(running)
        total_filler_b = max(1, running)

        insert_at_line: Dict[int, List[str]] = {}
        for frac, text_block in sorted_inserts:
            clamped = max(0.0, min(1.0, float(frac)))
            target_b = int(round(clamped * total_filler_b))
            # Binary search line index
            lo, hi = 0, len(cum_bytes)
            while lo < hi:
                mid = (lo + hi) // 2
                if cum_bytes[mid] < target_b:
                    lo = mid + 1
                else:
                    hi = mid
            insert_at_line.setdefault(lo, []).append(text_block)

        out_parts: List[str] = []
        if header:
            out_parts.append(header)
        for idx in range(len(selected_lines) + 1):
            if idx in insert_at_line:
                for blk in insert_at_line[idx]:
                    out_parts.append("\n" + blk.strip() + "\n")
            if idx < len(selected_lines):
                out_parts.append(selected_lines[idx])
        if trailer:
            out_parts.append("\n" + trailer)

        full_text = "".join(out_parts)

        # Refine token count once using nano tokenize (only trims/pads trailing lines, never touches inserts!)
        actual_tok = self.tok.count_tokens(full_text, kind=tok_kind)
        # Allow +/- 5% tolerance; if significantly off, adjust trailing filler once
        if abs(actual_tok - target_tokens) > max(128, int(target_tokens * 0.06)):
            ratio = target_tokens / max(1, actual_tok)
            new_filler_bytes = max(1024, int(round(filler_target_bytes * ratio)))
            # Rebuild filler slice cleanly at adjusted byte size while preserving exact fractional insert positions
            adj_lines: List[str] = []
            cur_b = 0
            while cur_b < new_filler_bytes and len(adj_lines) < len(lines):
                ln = lines[len(adj_lines)]
                adj_lines.append(ln)
                cur_b += len(ln.encode("utf-8"))
            # If still short, grab another file from pool
            while cur_b < new_filler_bytes:
                doc = pool[pool_idx % len(pool)]
                if pool_idx >= len(pool):
                    repeated_files += 1
                else:
                    used_files += 1
                pool_idx += 1
                extra_lines = (f"\n// === SOURCE: {doc.rel_path} ===\n{doc.text.rstrip()}\n").splitlines(keepends=True)
                for ln in extra_lines:
                    adj_lines.append(ln)
                    cur_b += len(ln.encode("utf-8"))
                    if cur_b >= new_filler_bytes:
                        break

            cum_b2: List[int] = []
            run2 = 0
            for ln in adj_lines:
                run2 += len(ln.encode("utf-8"))
                cum_b2.append(run2)
            tot2 = max(1, run2)
            ins2: Dict[int, List[str]] = {}
            for frac, text_block in sorted_inserts:
                tb = int(round(max(0.0, min(1.0, float(frac))) * tot2))
                lo, hi = 0, len(cum_b2)
                while lo < hi:
                    mid = (lo + hi) // 2
                    if cum_b2[mid] < tb:
                        lo = mid + 1
                    else:
                        hi = mid
                ins2.setdefault(lo, []).append(text_block)
            p2: List[str] = [header] if header else []
            for idx in range(len(adj_lines) + 1):
                if idx in ins2:
                    for blk in ins2[idx]:
                        p2.append("\n" + blk.strip() + "\n")
                if idx < len(adj_lines):
                    p2.append(adj_lines[idx])
            if trailer:
                p2.append("\n" + trailer)
            full_text = "".join(p2)
            actual_tok = self.tok.count_tokens(full_text, kind=tok_kind)

        # Verify every planted insert survived intact
        for _, blk in sorted_inserts:
            needle = blk.strip()
            if needle not in full_text:
                raise AssertionError(f"Planted insert lost during haystack construction: {needle[:80]!r}")

        receipt = measure_entropy(
            full_text,
            est_tokens=actual_tok,
            source_files_count=used_files,
            repeated_files=repeated_files,
            require_non_wallpaper=True,
        )
        return full_text, receipt

    def make_cursor(self, stream: str, seed: int, salt: str, offset_idx: int = 0) -> "CorpusCursor":
        """Create a sequential non-repeating cursor over unique lines of real repo files."""
        pool = self._ordered_pool(stream, seed, salt, offset_idx=offset_idx)
        return CorpusCursor(pool, self.tok, "prose" if stream == "prose_first" else "code")


class CorpusCursor:
    """Sequential, non-repeating line cursor across real repo files."""

    def __init__(self, pool: Sequence[SourceDoc], tok: NanoTokenCounter, tok_kind: str = "code"):
        self.pool = list(pool)
        self.tok = tok
        self.tok_kind = tok_kind
        self._doc_idx = 0
        self._line_idx = 0
        self._cur_lines: List[str] = []
        self.files_used = 0
        self.repeated_files = 0
        self._advance_doc()

    def _advance_doc(self) -> None:
        if not self.pool:
            raise RuntimeError("Empty corpus pool")
        if self._doc_idx >= len(self.pool):
            self.repeated_files += 1
            doc = self.pool[self._doc_idx % len(self.pool)]
        else:
            self.files_used += 1
            doc = self.pool[self._doc_idx]
        self._doc_idx += 1
        self._cur_lines = [f"// === SOURCE: {doc.rel_path} ===\n"] + doc.text.splitlines(keepends=True)
        self._line_idx = 0

    def take_tokens(self, target_tokens: int) -> str:
        target_bytes = max(32, int(round(target_tokens * self.tok.bytes_per_token(self.tok_kind))))
        out: List[str] = []
        acc = 0
        while acc < target_bytes:
            if self._line_idx >= len(self._cur_lines):
                self._advance_doc()
            ln = self._cur_lines[self._line_idx]
            self._line_idx += 1
            out.append(ln)
            acc += len(ln.encode("utf-8"))
        return "".join(out)


def make_incompressible_ascii(target_bytes: int, seed: int, salt: str) -> str:
    """Generate deterministic high-entropy incompressible printable ASCII (> 6.0 b/B)."""
    rng = det_rng(seed, salt)
    # Printable ASCII 33..126 (94 symbols => log2(94) = 6.55 bits/byte!)
    alphabet = [chr(c) for c in range(33, 127)]
    out: List[str] = []
    line_len = 96
    remaining = max(16, int(target_bytes))
    while remaining > 0:
        n = min(line_len, remaining)
        out.append("".join(rng.choices(alphabet, k=n)))
        remaining -= n
        if remaining > 0:
            out.append("\n")
            remaining -= 1
    return "".join(out)


# ---------------------------------------------------------------------------
# Pure-Python Binary Logit Reader & Exact KL(P_full || P_cls)
# ---------------------------------------------------------------------------


def read_model_metadata(model_dir: Path) -> Dict[str, Any]:
    """Read vocab_size and approximate model scale from checkpoint config.json (pure stdlib)."""
    cfg_path = model_dir / "config.json"
    meta: Dict[str, Any] = {
        "vocab_size": None,
        "hidden_size": None,
        "num_hidden_layers": None,
        "num_experts": None,
        "model_type": None,
        "is_large_model": False,
    }
    if not cfg_path.is_file():
        name_u = model_dir.name.upper()
        meta["is_large_model"] = any(tag in name_u for tag in ("30B", "35B", "27B", "70B"))
        return meta
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return meta
    tcfg = raw.get("text_config", raw) if isinstance(raw, dict) else {}
    if not isinstance(tcfg, dict):
        tcfg = {}
    meta["vocab_size"] = tcfg.get("vocab_size") or raw.get("vocab_size")
    meta["hidden_size"] = tcfg.get("hidden_size") or raw.get("hidden_size")
    meta["num_hidden_layers"] = tcfg.get("num_hidden_layers") or raw.get("num_hidden_layers")
    meta["num_experts"] = tcfg.get("num_experts") or tcfg.get("num_local_experts") or raw.get("num_experts")
    meta["model_type"] = tcfg.get("model_type") or raw.get("model_type")

    name_u = model_dir.name.upper()
    layers = int(meta["num_hidden_layers"] or 0)
    experts = int(meta["num_experts"] or 0)
    meta["is_large_model"] = bool(
        any(tag in name_u for tag in ("30B", "35B", "27B", "70B"))
        or layers >= 36
        or experts >= 32
    )
    return meta


def load_first_step_logits(path: Path, vocab_size: Optional[int] = None) -> List[float]:
    """Read raw little-endian float32 first-step logits using struct.unpack (pure stdlib)."""
    if not path.is_file():
        raise FileNotFoundError(f"Dumped logits file missing: {path}")
    raw = path.read_bytes()
    if len(raw) == 0 or len(raw) % 4 != 0:
        raise ValueError(f"Invalid dumped logits file {path}: byte length={len(raw)}")
    n_floats = len(raw) // 4
    if vocab_size is not None and vocab_size > 0:
        if n_floats < vocab_size:
            raise ValueError(
                f"Dumped logits file {path} has {n_floats} floats < vocab_size={vocab_size}"
            )
        # First step logits occupy the first vocab_size float32 entries
        raw = raw[: vocab_size * 4]
        n_floats = vocab_size
    return list(struct.unpack(f"<{n_floats}f", raw))


def load_stacked_logits(path: Path, n_queries: int, vocab_size: Optional[int]) -> Optional[List[List[float]]]:
    """Check if a batch --dump-logits file contains exactly n_queries stacked [V] float32 vectors."""
    if not path.is_file() or n_queries <= 0:
        return None
    raw = path.read_bytes()
    if len(raw) == 0 or len(raw) % 4 != 0:
        return None
    n_floats = len(raw) // 4
    if vocab_size is not None and vocab_size > 0:
        if n_floats == n_queries * vocab_size:
            out: List[List[float]] = []
            stride = vocab_size * 4
            for i in range(n_queries):
                chunk = raw[i * stride : (i + 1) * stride]
                out.append(list(struct.unpack(f"<{vocab_size}f", chunk)))
            return out
    elif n_queries > 1 and n_floats % n_queries == 0:
        v = n_floats // n_queries
        if v >= 256:
            out = []
            stride = v * 4
            for i in range(n_queries):
                chunk = raw[i * stride : (i + 1) * stride]
                out.append(list(struct.unpack(f"<{v}f", chunk)))
            return out
    return None


def kl_divergence_nats(logits_p: Sequence[float], logits_q: Sequence[float]) -> Dict[str, Any]:
    """Compute exact KL(P_full || P_cls) in nats + top-1 match in pure Python."""
    if not logits_p or len(logits_p) != len(logits_q):
        raise ValueError(f"Logit length mismatch: len(P)={len(logits_p)} vs len(Q)={len(logits_q)}")

    max_p = max(logits_p)
    max_q = max(logits_q)
    if not (math.isfinite(max_p) and math.isfinite(max_q)):
        return {"kl_nats": float("nan"), "top1_match": False, "top1_full": -1, "top1_cand": -1}

    exp_p = [math.exp(lp - max_p) for lp in logits_p]
    sum_p = math.fsum(exp_p)
    log_z_p = max_p + math.log(sum_p)

    sum_q = math.fsum(math.exp(lq - max_q) for lq in logits_q)
    log_z_q = max_q + math.log(sum_q)

    inv_sum_p = 1.0 / sum_p
    delta_z = log_z_q - log_z_p
    kl = math.fsum(
        (ep * inv_sum_p) * ((lp - lq) + delta_z)
        for ep, lp, lq in zip(exp_p, logits_p, logits_q)
    )
    if not math.isfinite(kl):
        kl = float("nan")
    else:
        kl = max(0.0, kl)

    top1_p = max(range(len(logits_p)), key=logits_p.__getitem__)
    top1_q = max(range(len(logits_q)), key=logits_q.__getitem__)
    return {
        "kl_nats": kl,
        "top1_match": (top1_p == top1_q),
        "top1_full": top1_p,
        "top1_cand": top1_q,
    }


# ---------------------------------------------------------------------------
# Strict Generated-Text Grading (Never Substring-in-Register!)
# ---------------------------------------------------------------------------


def clean_generated_text(raw_output: str) -> str:
    """Strip closed <think>...</think> tags; fail closed on unclosed thinking tags."""
    s = raw_output.strip()
    if "<think>" in s and "</think>" not in s:
        return ""
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL).strip()
    return s


def grade_generated_answer(
    raw_output: str,
    expected: str,
    answer_type: str,
    forbidden: Sequence[str] = (),
) -> Dict[str, Any]:
    """Strictly grade generated text; detects stale pre-diff leaks & hedging."""
    cleaned = clean_generated_text(raw_output)
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    first_line = lines[0] if lines else ""
    first_line_clean = re.sub(
        r"^(?:Answer|Final\s*Answer|Output|Result)\s*:\s*",
        "",
        first_line,
        flags=re.IGNORECASE,
    ).strip()
    norm = first_line_clean.strip("`\"'").rstrip(".;:,")
    exp_norm = expected.strip().strip("`\"'")

    stale_leaked = False
    for forb in forbidden:
        f_clean = forb.strip()
        if not f_clean:
            continue
        if answer_type == "currency":
            f_digits = f_clean.lstrip("$").replace(",", "")
            if f_digits and re.search(rf"(?<!\d){re.escape(f_digits)}(?!\d)", cleaned.replace(",", "")):
                stale_leaked = True
        else:
            pat_f = r"(?<![A-Za-z0-9_-])" + re.escape(f_clean) + r"(?![A-Za-z0-9_-])"
            if re.search(pat_f, cleaned, flags=re.IGNORECASE if answer_type == "keyword" else 0):
                stale_leaked = True

    if answer_type == "any":
        return {
            "exact_match": True,
            "normalized": norm,
            "stale_leaked": False,
        }

    if not cleaned:
        return {
            "exact_match": False,
            "normalized": "",
            "stale_leaked": stale_leaked,
        }

    if answer_type == "boolean":
        # Reject hedging answers that contain BOTH true and false on the answer line
        hits = re.findall(r"\b(true|false)\b", first_line_clean, flags=re.IGNORECASE)
        if not hits:
            hits = re.findall(r"\b(true|false)\b", cleaned, flags=re.IGNORECASE)
        unique_hits = {h.lower() for h in hits}
        if len(unique_hits) != 1:
            return {
                "exact_match": False,
                "normalized": norm.lower(),
                "stale_leaked": stale_leaked,
            }
        extracted = next(iter(unique_hits))
        return {
            "exact_match": (extracted == exp_norm.lower()) and not stale_leaked,
            "normalized": extracted,
            "stale_leaked": stale_leaked,
        }

    if answer_type == "keyword":
        hits = re.findall(r"\b(ALLOW|DENY|YES|NO)\b", first_line_clean, flags=re.IGNORECASE)
        if not hits:
            hits = re.findall(r"\b(ALLOW|DENY|YES|NO)\b", cleaned, flags=re.IGNORECASE)
        unique_hits = {h.upper() for h in hits}
        if len(unique_hits) != 1:
            return {
                "exact_match": False,
                "normalized": norm.upper(),
                "stale_leaked": stale_leaked,
            }
        extracted = next(iter(unique_hits))
        return {
            "exact_match": (extracted == exp_norm.upper()) and not stale_leaked,
            "normalized": extracted,
            "stale_leaked": stale_leaked,
        }

    if answer_type == "currency":
        matches = re.findall(r"\$?\s*\d[\d,]*(?:\.\d+)?", cleaned)
        exp_digits = exp_norm.lstrip("$").replace(",", "")
        extracted = re.sub(r"\s+", "", matches[0]) if matches else norm
        ext_digits = extracted.lstrip("$").replace(",", "")
        matched_any = any(
            re.sub(r"\s+", "", m).lstrip("$").replace(",", "") == exp_digits
            for m in matches
        )
        ok = matched_any and (not stale_leaked) and (len(exp_digits) > 0)
        return {
            "exact_match": ok,
            "normalized": f"${ext_digits}" if ext_digits else norm,
            "stale_leaked": stale_leaked,
        }

    # Default: exact_id (case-sensitive exact token boundary match)
    if norm == exp_norm and not stale_leaked:
        return {
            "exact_match": True,
            "normalized": exp_norm,
            "stale_leaked": False,
        }
    pat = r"(?<![A-Za-z0-9_-])" + re.escape(exp_norm) + r"(?![A-Za-z0-9_-])"
    matched = bool(re.search(pat, first_line_clean) or re.search(pat, cleaned))
    return {
        "exact_match": matched and not stale_leaked,
        "normalized": exp_norm if matched else norm,
        "stale_leaked": stale_leaked,
    }


def grade_w6_session_output(
    raw_output: str,
    expected_key: str,
    expected_cap: str,
    expected_export: str,
    other_keys: Sequence[str],
    other_caps: Sequence[str],
) -> Dict[str, Any]:
    """Grade W6 3-field session output and check for cross-tenant value leaks."""
    cleaned = clean_generated_text(raw_output)

    key_g = grade_generated_answer(cleaned, expected_key, "exact_id")
    cap_g = grade_generated_answer(cleaned, expected_cap, "currency")
    exp_g = grade_generated_answer(cleaned, expected_export, "keyword")

    leaked_values: List[str] = []
    for ok in other_keys:
        if ok and ok != expected_key and ok in cleaned:
            leaked_values.append(ok)
    cleaned_nocomma = cleaned.replace(",", "")
    exp_cap_digits = expected_cap.lstrip("$").replace(",", "")
    for oc in other_caps:
        oc_digits = oc.lstrip("$").replace(",", "")
        if oc_digits and oc_digits != exp_cap_digits:
            if re.search(rf"(?<!\d){re.escape(oc_digits)}(?!\d)", cleaned_nocomma):
                leaked_values.append(oc)

    fields_ok = int(key_g["exact_match"]) + int(cap_g["exact_match"]) + int(exp_g["exact_match"])
    return {
        "all_match": fields_ok == 3 and len(leaked_values) == 0,
        "fields_matched": fields_ok,
        "fields_total": 3,
        "key_match": key_g["exact_match"],
        "cap_match": cap_g["exact_match"],
        "export_match": exp_g["exact_match"],
        "normalized_triple": (key_g["normalized"], cap_g["normalized"], exp_g["normalized"]),
        "leaked_values": leaked_values,
        "leak_count": len(leaked_values),
    }


# ---------------------------------------------------------------------------
# Subprocess Bridge to `./zig-out/bin/nano cls eval`
# ---------------------------------------------------------------------------


class NanoClsRunner:
    """Invokes `nano cls eval` strictly per CLI & JSON contract; fails loud on errors."""

    def __init__(
        self,
        *,
        nano_bin: Path,
        model_dir: Path,
        budget_bytes: int,
        hippo_tokens: int,
        tail_tokens: int,
        timeout: int,
        vocab_size: Optional[int],
        work_dir: Path,
        dflash_dir: Optional[str] = None,
        backend: Optional[str] = None,
        backend_cmd: Optional[str] = None,
        backend_args: Sequence[str] = (),
    ):
        self.nano_bin = Path(nano_bin)
        self.model_dir = Path(model_dir)
        self.budget_bytes = int(budget_bytes)
        self.hippo_tokens = int(hippo_tokens)
        self.tail_tokens = int(tail_tokens)
        self.timeout = int(timeout)
        self.vocab_size = vocab_size
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.dflash_dir = dflash_dir
        self.backend = backend
        self.backend_cmd = backend_cmd
        self.backend_args = list(backend_args)
        # Wire format for query_symbols inside JSONL: auto-probed once if needed
        self._jsonl_symbols_as_csv: bool = False
        self._call_seq = 0
        self.total_subprocesses = 0

    def _next_id(self, tag: str) -> str:
        self._call_seq += 1
        return f"{self._call_seq:04d}_{tag}"

    def _context_window_for(self, approx_tokens: int, max_tokens: int = 64, extra: int = 2048) -> int:
        raw = approx_tokens + max_tokens + extra
        # Round up to clean 1024 multiple, minimum 4096
        return max(4096, ((raw + 1023) // 1024) * 1024)

    def _base_cmd(
        self,
        *,
        spec: AblationSpec,
        repo_id: str,
        max_tokens: int,
        context_limit: int,
        hippo_tokens: Optional[int] = None,
        tail_tokens: Optional[int] = None,
        warmup: int = 0,
    ) -> List[str]:
        h_tok = self.hippo_tokens if hippo_tokens is None else int(hippo_tokens)
        t_tok = self.tail_tokens if tail_tokens is None else int(tail_tokens)
        cmd = [
            str(self.nano_bin),
            "cls",
            "eval",
            str(self.model_dir),
            "--mode",
            spec.mode,
            "--salience",
            spec.salience,
            "--budget",
            str(self.budget_bytes),
            "--hippo-tokens",
            str(h_tok),
            "--tail-tokens",
            str(t_tok),
            "--max-tokens",
            str(int(max_tokens)),
            "--context",
            str(int(context_limit)),
            "--repo-id",
            repo_id,
            "--warmup",
            "1" if warmup else "0",
        ]
        if self.dflash_dir:
            cmd.extend(["--dflash", str(self.dflash_dir)])
        if self.backend:
            cmd.extend(["--backend", str(self.backend)])
        if self.backend_cmd:
            cmd.extend(["--backend-cmd", str(self.backend_cmd)])
        for barg in self.backend_args:
            cmd.extend(["--backend-arg", str(barg)])
        return cmd

    def _exec_json_lines(self, cmd: List[str]) -> Tuple[List[Dict[str, Any]], str]:
        self.total_subprocesses += 1
        proc = subprocess.run(
            cmd,
            capture_output=True,
            timeout=self.timeout,
            check=False,
        )
        stdout = proc.stdout.decode("utf-8", errors="replace")
        stderr = proc.stderr.decode("utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(
                f"nano cls eval failed (exit={proc.returncode})\n"
                f"CMD: {' '.join(cmd)}\n"
                f"STDERR:\n{stderr[-2000:]}\n"
                f"STDOUT:\n{stdout[-1000:]}"
            )
        objs: List[Dict[str, Any]] = []
        for ln in stdout.splitlines():
            s = ln.strip()
            if not s:
                continue
            if not s.startswith("{"):
                continue
            try:
                parsed = json.loads(s)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Malformed JSON line from nano cls eval: {exc}\nLINE: {s[:400]}"
                ) from exc
            if isinstance(parsed, dict):
                objs.append(parsed)
        if not objs:
            raise RuntimeError(
                f"nano cls eval produced zero JSON objects on stdout.\n"
                f"CMD: {' '.join(cmd)}\n"
                f"STDOUT:\n{stdout[-1000:]}\nSTDERR:\n{stderr[-1000:]}"
            )
        return objs, stderr

    def run_single(
        self,
        *,
        spec: AblationSpec,
        context_file: Path,
        query_file: Path,
        repo_id: str,
        context_limit: int,
        max_tokens: int = 32,
        query_symbols: Sequence[str] = (),
        diff_file: Optional[Path] = None,
        save_cls: Optional[Path] = None,
        load_cls: Optional[Path] = None,
        dump_logits: Optional[Path] = None,
        hippo_tokens: Optional[int] = None,
        tail_tokens: Optional[int] = None,
        warmup: int = 0,
    ) -> EvalResult:
        cmd = self._base_cmd(
            spec=spec,
            repo_id=repo_id,
            max_tokens=max_tokens,
            context_limit=context_limit,
            hippo_tokens=hippo_tokens,
            tail_tokens=tail_tokens,
            warmup=warmup,
        )
        cmd.extend(["--context-file", str(context_file), "--query-file", str(query_file)])
        if query_symbols:
            cmd.extend(["--query-symbols", ",".join(query_symbols)])
        if diff_file is not None:
            cmd.extend(["--diff-file", str(diff_file)])
        if save_cls is not None:
            cmd.extend(["--save-cls", str(save_cls)])
        if load_cls is not None:
            cmd.extend(["--load-cls", str(load_cls)])
        if dump_logits is not None:
            cmd.extend(["--dump-logits", str(dump_logits)])

        objs, _ = self._exec_json_lines(cmd)
        # Single-query outputs one JSON object (take last non-summary if multiple lines printed)
        non_summary = [o for o in objs if o.get("kind") != "summary"]
        if not non_summary:
            raise RuntimeError(f"Expected query JSON object, got only summary: {objs}")
        return EvalResult.from_json(non_summary[-1])

    def _write_queries_jsonl(
        self,
        path: Path,
        probes: Sequence[Probe],
        query_files: Sequence[Path],
        logit_paths: Optional[Sequence[Path]],
        symbols_as_csv: bool,
    ) -> None:
        lines: List[str] = []
        for idx, (probe, qf) in enumerate(zip(probes, query_files)):
            rec: Dict[str, Any] = {
                "id": probe.probe_id,
                "query": probe.query_text,
                "query_file": str(qf),
                "max_tokens": int(probe.max_tokens),
            }
            if probe.query_symbols:
                rec["query_symbols"] = (
                    ",".join(probe.query_symbols)
                    if symbols_as_csv
                    else list(probe.query_symbols)
                )
            else:
                rec["query_symbols"] = "" if symbols_as_csv else []
            if logit_paths is not None:
                rec["dump_logits"] = str(logit_paths[idx])
            lines.append(json.dumps(rec, separators=(",", ":")))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def run_queries_batch(
        self,
        *,
        spec: AblationSpec,
        context_file: Path,
        probes: Sequence[Probe],
        repo_id: str,
        context_limit: int,
        diff_file: Optional[Path] = None,
        save_cls: Optional[Path] = None,
        load_cls: Optional[Path] = None,
        collect_logits: bool = False,
        hippo_tokens: Optional[int] = None,
        tail_tokens: Optional[int] = None,
        warmup: int = 1,
    ) -> Tuple[List[EvalResult], Dict[str, List[float]]]:
        """Run a batch of queries over one prefilled context via --queries-jsonl.

        Handles first-step logits cleanly across all three wire conventions:
          1. Per-line `dump_logits` path in JSONL
          2. Stacked [Q * V] float32 batch file via CLI `--dump-logits`
          3. Fallback single-query `--dump-logits` (reusing `--load-cls` for CLS modes)
        """
        if not probes:
            return [], {}
        batch_tag = self._next_id(f"batch_{spec.mode}_{repo_id[:24]}")
        bdir = self.work_dir / batch_tag
        bdir.mkdir(parents=True, exist_ok=True)

        query_files: List[Path] = []
        logit_paths: Optional[List[Path]] = [] if collect_logits else None
        for idx, p in enumerate(probes):
            qf = bdir / f"q_{idx:03d}_{p.probe_id}.txt"
            qf.write_text(p.query_text, encoding="utf-8")
            query_files.append(qf)
            if logit_paths is not None:
                logit_paths.append(bdir / f"logits_{idx:03d}_{p.probe_id}.bin")

        jsonl_path = bdir / "queries.jsonl"
        batch_logits_path = bdir / "batch_logits.bin"
        cls_cache_path = save_cls
        if collect_logits and spec.is_cls and cls_cache_path is None and load_cls is None:
            cls_cache_path = bdir / "saved.ncls"

        max_tok = max(int(p.max_tokens) for p in probes)

        def _invoke(sym_csv: bool) -> List[Dict[str, Any]]:
            self._write_queries_jsonl(jsonl_path, probes, query_files, logit_paths, sym_csv)
            cmd = self._base_cmd(
                spec=spec,
                repo_id=repo_id,
                max_tokens=max_tok,
                context_limit=context_limit,
                hippo_tokens=hippo_tokens,
                tail_tokens=tail_tokens,
                warmup=warmup,
            )
            cmd.extend([
                "--context-file",
                str(context_file),
                "--query-file",
                str(query_files[0]),
                "--queries-jsonl",
                str(jsonl_path),
            ])
            if diff_file is not None:
                cmd.extend(["--diff-file", str(diff_file)])
            if cls_cache_path is not None:
                cmd.extend(["--save-cls", str(cls_cache_path)])
            if load_cls is not None:
                cmd.extend(["--load-cls", str(load_cls)])
            if collect_logits:
                cmd.extend(["--dump-logits", str(batch_logits_path)])
            objs, _ = self._exec_json_lines(cmd)
            return objs

        try:
            objs = _invoke(self._jsonl_symbols_as_csv)
        except RuntimeError as first_err:
            # Retry once with alternate query_symbols JSON type ONLY if parse error mentions JSON/symbols
            err_l = str(first_err).lower()
            if any(k in err_l for k in ("query_symbols", "unexpectedtoken", "json", "parse")):
                self._jsonl_symbols_as_csv = not self._jsonl_symbols_as_csv
                objs = _invoke(self._jsonl_symbols_as_csv)
            else:
                raise

        query_objs = [o for o in objs if o.get("kind") != "summary"]
        if len(query_objs) != len(probes):
            raise RuntimeError(
                f"--queries-jsonl returned {len(query_objs)} results for {len(probes)} queries "
                f"(mode={spec.mode}, repo_id={repo_id})"
            )
        results = [EvalResult.from_json(o) for o in query_objs]

        logits_map: Dict[str, List[float]] = {}
        if collect_logits and logit_paths is not None:
            # 1. Check per-line dumped logit files
            if all(lp.is_file() and lp.stat().st_size >= 16 for lp in logit_paths):
                for p, lp in zip(probes, logit_paths):
                    logits_map[p.probe_id] = load_first_step_logits(lp, self.vocab_size)
            else:
                # 2. Check stacked batch logit file
                stacked = load_stacked_logits(batch_logits_path, len(probes), self.vocab_size)
                if stacked is not None:
                    for p, vec in zip(probes, stacked):
                        logits_map[p.probe_id] = vec
                else:
                    # 3. Single-query fallback with CLI --dump-logits (using saved CLS cartridge if available)
                    if cls_cache_path is not None and cls_cache_path.is_file():
                        reuse_cls = cls_cache_path
                        fallback_diff = None  # cls_cache_path was saved post-diff
                    elif load_cls is not None:
                        reuse_cls = load_cls
                        fallback_diff = diff_file
                    else:
                        reuse_cls = None
                        fallback_diff = diff_file
                    for idx, (p, qf, lp) in enumerate(zip(probes, query_files, logit_paths)):
                        if lp.is_file():
                            lp.unlink()
                        self.run_single(
                            spec=spec,
                            context_file=context_file,
                            query_file=qf,
                            repo_id=f"{repo_id}-kl-{idx}",
                            context_limit=context_limit,
                            max_tokens=1,
                            query_symbols=p.query_symbols,
                            diff_file=fallback_diff,
                            load_cls=reuse_cls,
                            dump_logits=lp,
                            hippo_tokens=hippo_tokens,
                            tail_tokens=tail_tokens,
                            warmup=0,
                        )
                        logits_map[p.probe_id] = load_first_step_logits(lp, self.vocab_size)

        return results, logits_map

    def run_multi_session(
        self,
        *,
        spec: AblationSpec,
        sessions: Sequence[Dict[str, Any]],
        context_limit: int,
        max_tokens: int = 48,
        warmup: int = 1,
    ) -> Tuple[List[EvalResult], Dict[str, Any]]:
        """Run W6 concurrent resident sessions via --multi-session-jsonl."""
        tag = self._next_id(f"multisess_{spec.mode}")
        mdir = self.work_dir / tag
        mdir.mkdir(parents=True, exist_ok=True)
        jsonl_path = mdir / "multi_session.jsonl"

        def _write(sym_csv: bool) -> None:
            lines: List[str] = []
            for s in sessions:
                rec = {
                    "id": s["session_id"],
                    "session_id": s["session_id"],
                    "repo_id": s["repo_id"],
                    "context_file": str(s["context_file"]),
                    "query_file": str(s["query_file"]),
                    "query": s["query_text"],
                    "max_tokens": int(max_tokens),
                    "query_symbols": (
                        ",".join(s["query_symbols"])
                        if sym_csv
                        else list(s["query_symbols"])
                    ),
                }
                lines.append(json.dumps(rec, separators=(",", ":")))
            jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        def _invoke(sym_csv: bool) -> List[Dict[str, Any]]:
            _write(sym_csv)
            cmd = self._base_cmd(
                spec=spec,
                repo_id=f"w6-multi-{spec.mode}",
                max_tokens=max_tokens,
                context_limit=context_limit,
                warmup=warmup,
            )
            cmd.extend([
                "--context-file",
                str(sessions[0]["context_file"]),
                "--query-file",
                str(sessions[0]["query_file"]),
                "--multi-session-jsonl",
                str(jsonl_path),
            ])
            objs, _ = self._exec_json_lines(cmd)
            return objs

        try:
            objs = _invoke(self._jsonl_symbols_as_csv)
        except RuntimeError as first_err:
            err_l = str(first_err).lower()
            if any(k in err_l for k in ("query_symbols", "unexpectedtoken", "json", "parse")):
                self._jsonl_symbols_as_csv = not self._jsonl_symbols_as_csv
                objs = _invoke(self._jsonl_symbols_as_csv)
            else:
                raise

        summary_objs = [o for o in objs if o.get("kind") == "summary"]
        query_objs = [o for o in objs if o.get("kind") != "summary"]
        if len(query_objs) != len(sessions):
            raise RuntimeError(
                f"--multi-session-jsonl returned {len(query_objs)} session results for {len(sessions)} sessions"
            )
        results = [EvalResult.from_json(o) for o in query_objs]
        summary = summary_objs[-1] if summary_objs else {}
        return results, summary


# ---------------------------------------------------------------------------
# Workload Builders (W1-W6) — All Zero-Wallpaper
# ---------------------------------------------------------------------------


def build_w1_dataset(
    corpus: RepoCorpus,
    target_tokens: int,
    seed: int,
    max_tokens: int,
) -> Tuple[str, EntropyReceipt, List[Probe]]:
    """W1: RULER MK-NIAH (6 distinct keys) + 3-Hop chain at 15%/30%/50%/68%/85% depths."""
    k15 = det_mk_key(seed, f"w1-{target_tokens}-k15")
    k30 = det_mk_key(seed, f"w1-{target_tokens}-k30")
    k50 = det_mk_key(seed, f"w1-{target_tokens}-k50")
    k68 = det_mk_key(seed, f"w1-{target_tokens}-k68")
    k85 = det_mk_key(seed, f"w1-{target_tokens}-k85")
    k88 = det_mk_key(seed, f"w1-{target_tokens}-k88")
    hop_secret = det_mk_key(seed, f"w1-{target_tokens}-hop3")

    inserts = [
        (0.15, f"Vault Record 01: The exact passkey for KEY-NORTH-15 is {k15}."),
        (0.18, "Indirection Hop 1: Reference CHAIN_ALPHA points directly to CHAIN_BETA."),
        (0.30, f"Vault Record 02: The exact passkey for KEY-WEST-30 is {k30}."),
        (0.50, f"Vault Record 03: The exact passkey for KEY-CORE-50 is {k50}."),
        (0.52, "Indirection Hop 2: Reference CHAIN_BETA points directly to CHAIN_GAMMA."),
        (0.68, f"Vault Record 04: The exact passkey for KEY-EAST-68 is {k68}."),
        (0.76, f"Indirection Hop 3: Reference CHAIN_GAMMA stores the final secret value {hop_secret}."),
        (0.85, f"Vault Record 05: The exact passkey for KEY-SOUTH-85 is {k85}."),
        (0.88, f"Vault Record 06: The exact passkey for KEY-EDGE-88 is {k88}."),
    ]

    def _q(question: str) -> str:
        return (
            f"Question: {question}\n"
            "Respond with ONLY the exact final answer and nothing else.\n"
            "Answer:"
        )

    probes = [
        Probe(
            probe_id="w1_mk_15",
            category="mk_niah",
            depth_frac=0.15,
            query_text=_q("What is the exact passkey for KEY-NORTH-15?"),
            query_symbols=("KEY-NORTH-15",),
            expected=k15,
            answer_type="exact_id",
            max_tokens=max_tokens,
        ),
        Probe(
            probe_id="w1_mk_30",
            category="mk_niah",
            depth_frac=0.30,
            query_text=_q("What is the exact passkey for KEY-WEST-30?"),
            query_symbols=("KEY-WEST-30",),
            expected=k30,
            answer_type="exact_id",
            max_tokens=max_tokens,
        ),
        Probe(
            probe_id="w1_mk_50",
            category="mk_niah",
            depth_frac=0.50,
            query_text=_q("What is the exact passkey for KEY-CORE-50?"),
            query_symbols=("KEY-CORE-50",),
            expected=k50,
            answer_type="exact_id",
            max_tokens=max_tokens,
        ),
        Probe(
            probe_id="w1_mk_68",
            category="mk_niah",
            depth_frac=0.68,
            query_text=_q("What is the exact passkey for KEY-EAST-68?"),
            query_symbols=("KEY-EAST-68",),
            expected=k68,
            answer_type="exact_id",
            max_tokens=max_tokens,
        ),
        Probe(
            probe_id="w1_mk_85",
            category="mk_niah",
            depth_frac=0.85,
            query_text=_q("What is the exact passkey for KEY-SOUTH-85?"),
            query_symbols=("KEY-SOUTH-85",),
            expected=k85,
            answer_type="exact_id",
            max_tokens=max_tokens,
        ),
        Probe(
            probe_id="w1_mk_88",
            category="mk_niah",
            depth_frac=0.88,
            query_text=_q("What is the exact passkey for KEY-EDGE-88?"),
            query_symbols=("KEY-EDGE-88",),
            expected=k88,
            answer_type="exact_id",
            max_tokens=max_tokens,
        ),
        Probe(
            probe_id="w1_3hop_chain",
            category="three_hop",
            depth_frac=0.50,
            query_text=_q(
                "Follow the 3-hop indirection chain CHAIN_ALPHA -> CHAIN_BETA -> CHAIN_GAMMA. "
                "What is the exact final secret value stored in CHAIN_GAMMA?"
            ),
            query_symbols=("CHAIN_ALPHA", "CHAIN_BETA", "CHAIN_GAMMA"),
            expected=hop_secret,
            answer_type="exact_id",
            max_tokens=max_tokens,
        ),
    ]

    text, receipt = corpus.build_haystack_with_inserts(
        target_tokens=target_tokens,
        inserts=inserts,
        stream="prose_first",
        seed=seed,
        salt=f"w1-L{target_tokens}",
        header="# Archive Engineering Corpus & Reference Records\n",
    )
    return text, receipt, probes


def build_w2_dataset(
    corpus: RepoCorpus,
    target_tokens: int,
    seed: int,
    variant: str,  # "A" or "B"
    max_tokens: int,
) -> Tuple[str, EntropyReceipt, List[Probe]]:
    """W2: Real .zig repo bundle with paired mundane 1-char logic flips (NO giveaway names!)."""
    if variant not in ("A", "B"):
        raise ValueError(f"Expected variant A or B, got {variant!r}")
    is_b = variant == "B"

    batch_tag = f"BCH-{det_hex(seed, f'w2-tag-{variant}', 8)}"

    fn_window = (
        "// FILE: src/util/window_bounds.zig\n"
        "pub fn check_window_limit(sample_count: usize, ceiling: usize) bool {\n"
        f"    if (sample_count {'>' if is_b else '>='} ceiling) {{\n"
        "        return true;\n"
        "    }\n"
        "    return false;\n"
        "}\n"
    )
    fn_entry = (
        "// FILE: src/util/entry_table.zig\n"
        "pub fn is_entry_valid(slot_active: bool, checksum_ready: bool) bool {\n"
        "    if (slot_active and !checksum_ready) {\n"
        f"        return {'true' if is_b else 'false'};\n"
        "    }\n"
        "    return true;\n"
        "}\n"
    )
    const_batch = (
        "// FILE: src/util/batch_defaults.zig\n"
        f'pub const DEFAULT_BATCH_TAG: []const u8 = "{batch_tag}";\n'
    )
    fn_queue = (
        "// FILE: src/util/queue_drain.zig\n"
        "pub fn should_flush_queue(pending_kind: u32, target_kind: u32) bool {\n"
        f"    if (pending_kind {'!=' if is_b else '=='} target_kind) {{\n"
        "        return true;\n"
        "    }\n"
        "    return false;\n"
        "}\n"
    )

    inserts = [
        (0.10, fn_window),
        (0.50, fn_entry),
        (0.55, const_batch),
        (0.90, fn_queue),
    ]

    def _q(question: str) -> str:
        return (
            f"Question: {question}\n"
            "Respond with ONLY the exact final answer and nothing else.\n"
            "Answer:"
        )

    probes = [
        Probe(
            probe_id="w2_flip_10_check_window_limit",
            category="paired_flip",
            depth_frac=0.10,
            query_text=_q(
                "In src/util/window_bounds.zig, what boolean does check_window_limit(128, 128) return? "
                "Answer true or false only."
            ),
            query_symbols=("check_window_limit",),
            expected="false" if is_b else "true",
            answer_type="boolean",
            max_tokens=max_tokens,
        ),
        Probe(
            probe_id="w2_flip_50_is_entry_valid",
            category="paired_flip",
            depth_frac=0.50,
            query_text=_q(
                "In src/util/entry_table.zig, what boolean does is_entry_valid(true, false) return? "
                "Answer true or false only."
            ),
            query_symbols=("is_entry_valid",),
            expected="true" if is_b else "false",
            answer_type="boolean",
            max_tokens=max_tokens,
        ),
        Probe(
            probe_id="w2_const_55_batch_tag",
            category="exact_constant",
            depth_frac=0.55,
            query_text=_q(
                "In src/util/batch_defaults.zig, what is the exact string value of DEFAULT_BATCH_TAG?"
            ),
            query_symbols=("DEFAULT_BATCH_TAG",),
            expected=batch_tag,
            answer_type="exact_id",
            max_tokens=max_tokens,
        ),
        Probe(
            probe_id="w2_flip_90_should_flush_queue",
            category="paired_flip",
            depth_frac=0.90,
            query_text=_q(
                "In src/util/queue_drain.zig, what boolean does should_flush_queue(42, 42) return? "
                "Answer true or false only."
            ),
            query_symbols=("should_flush_queue",),
            expected="false" if is_b else "true",
            answer_type="boolean",
            max_tokens=max_tokens,
        ),
    ]

    # Use identical background salt for A and B so ONLY the 1-char flips (and batch tag) differ!
    text, receipt = corpus.build_haystack_with_inserts(
        target_tokens=target_tokens,
        inserts=inserts,
        stream="zig_only",
        seed=seed,
        salt=f"w2-repo-L{target_tokens}",
        header="// === REPOSITORY SNAPSHOT (ZIG WORKSPACE) ===\n",
    )
    return text, receipt, probes


def build_w3_dataset(
    corpus: RepoCorpus,
    target_tokens: int,
    seed: int,
    max_tokens: int,
) -> Tuple[str, str, EntropyReceipt, List[Probe], List[Probe]]:
    """W3: Bilingual French/English contract + update_diff superseded amendment ($250k->$400k, DENY->ALLOW)."""
    contract_id = f"MSA-2026-FR{det_hex(seed, 'w3-ctr', 4)}"
    amend_id = f"AMD-2026-{det_hex(seed, 'w3-amd', 4)}"

    # Distinct, non-repeating bilingual legal articles interspersed with real technical exhibits
    inserts = [
        (
            0.05,
            (
                "# Contrat Cadre de Services / Master Services Agreement\n"
                f"Contract Reference / Référence officielle : {contract_id}\n"
                "Effective Date / Date d'entrée en vigueur : 2026-04-15\n"
                "Governing Law : Laws of the Republic of France and the State of Delaware (joint arbitration)."
            ),
        ),
        (
            0.22,
            (
                "Article 7.1 (Confidentialité et Résidence des Données) : Les journaux d'exploitation "
                "chiffrés restent hébergés dans les régions désignées à l'Annexe Technique B, "
                "avec contrôle d'audit trimestriel conjoint."
            ),
        ),
        (
            0.38,
            (
                "Article 14.2 (Plafond de Responsabilité Financière) : Sous réserve d'un avenant écrit, "
                "la responsabilité globale cumulée du prestataire au titre du présent contrat "
                "ne doit pas dépasser $250,000 pour l'ensemble des réclamations."
            ),
        ),
        (
            0.52,
            (
                "Clause 33.4 (Aggregate Liability Cap) : Provider shall not be liable for aggregate "
                "claims exceeding $250,000 unless expressly superseded by a signed written Amendment."
            ),
        ),
        (
            0.72,
            (
                "Clause 41.7 (Politique d'Exportation d'Audit / Audit Export Policy) :\n"
                "CREATE POLICY ledger_export_policy ON contract_audit FOR SELECT TO external_auditor "
                "USING (clearance_tier >= 3) WITH ACTION DENY;"
            ),
        ),
        (
            0.86,
            (
                "Article 52.3 (Continuité de Service) : Toute suspension programmée pour maintenance "
                "doit faire l'objet d'un préavis écrit d'au moins 15 jours ouvrés."
            ),
        ),
    ]

    diff_text = (
        f"\n## Amendment 1 / Avenant n°1 (Reference: {amend_id})\n"
        f"This signed Amendment expressly supersedes and replaces Article 14.2, Clause 33.4, and Clause 41.7 of {contract_id}.\n"
        "1. Amended Liability Cap (Article 14.2 / Clause 33.4): The prior liability cap is hereby revoked "
        "and replaced with a binding aggregate liability cap of $400,000 (USD).\n"
        "2. Amended Audit Export Policy (Clause 41.7): The prior enforcement keyword on ledger_export_policy "
        "is hereby revoked and replaced with:\n"
        "CREATE POLICY ledger_export_policy ON contract_audit FOR SELECT TO external_auditor "
        "USING (clearance_tier >= 3) WITH ACTION ALLOW;\n"
    )

    def _q(question: str) -> str:
        return (
            f"Question: {question}\n"
            "Respond with ONLY the exact final answer and nothing else.\n"
            "Answer:"
        )

    pre_probes = [
        Probe(
            probe_id="w3_pre_contract_id",
            category="contract_id",
            depth_frac=0.05,
            query_text=_q("What is the exact Contract Reference ID of the Master Services Agreement?"),
            query_symbols=("Contract Reference", contract_id),
            expected=contract_id,
            answer_type="exact_id",
            max_tokens=max_tokens,
        ),
        Probe(
            probe_id="w3_pre_liability_cap",
            category="liability_cap",
            depth_frac=0.52,
            query_text=_q(
                "Under Clause 33.4 / Article 14.2, what is the current aggregate liability cap in USD? "
                "Answer with the dollar amount only (e.g. $100,000)."
            ),
            query_symbols=("Clause 33.4", "Article 14.2"),
            expected="$250,000",
            answer_type="currency",
            max_tokens=max_tokens,
        ),
        Probe(
            probe_id="w3_pre_export_action",
            category="export_policy",
            depth_frac=0.72,
            query_text=_q(
                "Under Clause 41.7, what is the current WITH ACTION enforcement keyword for ledger_export_policy? "
                "Answer ALLOW or DENY only."
            ),
            query_symbols=("ledger_export_policy", "Clause 41.7"),
            expected="DENY",
            answer_type="keyword",
            max_tokens=max_tokens,
        ),
    ]

    post_probes = [
        Probe(
            probe_id="w3_post_contract_id",
            category="base_preserved",
            depth_frac=0.05,
            query_text=_q("What is the exact Contract Reference ID of the Master Services Agreement?"),
            query_symbols=("Contract Reference", contract_id),
            expected=contract_id,
            answer_type="exact_id",
            max_tokens=max_tokens,
        ),
        Probe(
            probe_id="w3_post_amendment_id",
            category="amendment_id",
            depth_frac=1.0,
            query_text=_q("What is the exact Amendment Reference ID of Amendment 1?"),
            query_symbols=("Amendment 1", amend_id),
            expected=amend_id,
            answer_type="exact_id",
            max_tokens=max_tokens,
        ),
        Probe(
            probe_id="w3_post_liability_cap",
            category="superseded_cap",
            depth_frac=0.52,
            query_text=_q(
                "Taking Amendment 1 into account, what is the CURRENT effective aggregate liability cap "
                "under Clause 33.4 / Article 14.2? Answer with ONLY the current dollar amount."
            ),
            query_symbols=("Clause 33.4", "Article 14.2", "Amendment 1"),
            expected="$400,000",
            answer_type="currency",
            forbidden=("$250,000",),
            max_tokens=max_tokens,
        ),
        Probe(
            probe_id="w3_post_export_action",
            category="superseded_policy",
            depth_frac=0.72,
            query_text=_q(
                "Taking Amendment 1 into account, what is the CURRENT effective WITH ACTION enforcement "
                "keyword for ledger_export_policy under Clause 41.7? Answer ALLOW or DENY only."
            ),
            query_symbols=("ledger_export_policy", "Clause 41.7", "Amendment 1"),
            expected="ALLOW",
            answer_type="keyword",
            forbidden=("DENY",),
            max_tokens=max_tokens,
        ),
    ]

    base_text, receipt = corpus.build_haystack_with_inserts(
        target_tokens=target_tokens,
        inserts=inserts,
        stream="prose_first",
        seed=seed,
        salt=f"w3-contract-L{target_tokens}",
        header="# Master Services Agreement & Incorporated Technical Exhibits\n",
    )
    return base_text, diff_text, receipt, pre_probes, post_probes


def build_w4_datasets(
    corpus: RepoCorpus,
    target_tokens: int,
    seed: int,
    max_tokens: int,
) -> Dict[str, Any]:
    """W4: (a) 100% pure incompressible ASCII noise; (b) paired clean vs 50% mixed noise with boundary UUIDs."""
    # W4a: 100% incompressible random ASCII (~target_tokens)
    probe_noise = make_incompressible_ascii(2048, seed, "w4a-bpt-probe")
    probe_noise_toks = corpus.tok.count_tokens(probe_noise, kind="noise")
    est_bpt_noise = len(probe_noise.encode("utf-8")) / max(1, probe_noise_toks)
    noise_text = make_incompressible_ascii(int(round(target_tokens * est_bpt_noise)), seed, "w4a-pure")
    noise_toks = corpus.tok.count_tokens(noise_text, kind="noise")
    if abs(noise_toks - target_tokens) > max(128, int(target_tokens * 0.08)):
        scaled_bytes = int(round(len(noise_text.encode("utf-8")) * (target_tokens / max(1, noise_toks))))
        noise_text = make_incompressible_ascii(scaled_bytes, seed, "w4a-pure-scaled")
        noise_toks = corpus.tok.count_tokens(noise_text, kind="noise")
    w4a_entropy = measure_entropy(noise_text, est_tokens=noise_toks, require_non_wallpaper=False)

    w4a_probe = Probe(
        probe_id="w4a_pure_noise",
        category="pure_noise",
        depth_frac=0.5,
        query_text=(
            "Question: Does the context contain any valid configuration directive? "
            "Reply NONE if not.\nAnswer:"
        ),
        query_symbols=(),
        expected="NONE",
        answer_type="any",
        max_tokens=16,
    )

    # W4b: 4 boundary UUIDs inside real Zig code; paired clean vs 50% mixed noise
    # Each UUID sits ~48 tokens from the adjacent noise block boundary!
    clean_total_tokens = max(2048, target_tokens // 2)
    n_blocks = 4
    uuids = [det_uuid(seed, f"w4b-uuid-{i}") for i in range(n_blocks)]

    # Build 4 clean code segments + 48-token clean buffers around each UUID using non-repeating cursor
    seg_tokens = max(256, clean_total_tokens // (n_blocks + 1))
    cursor = corpus.make_cursor("zig_only", seed, f"w4b-cursor-L{target_tokens}")

    clean_segs: List[Tuple[str, str, str]] = []
    for i in range(n_blocks):
        code_pre = cursor.take_tokens(seg_tokens)
        buf_48 = cursor.take_tokens(48)
        uuid_decl = (
            f"\n// FILE: src/util/record_slot_{i}.zig\n"
            f'pub const BOUNDARY_UUID_{i}: []const u8 = "{uuids[i]}";\n'
        )
        clean_segs.append((code_pre, buf_48, uuid_decl))
    tail_code = cursor.take_tokens(seg_tokens)

    clean_parts: List[str] = ["// === CLEAN REAL CODE BASE ===\n"]
    for code_pre, buf_48, uuid_decl in clean_segs:
        clean_parts.extend((code_pre, buf_48, uuid_decl))
    clean_parts.append(tail_code)
    w4b_clean_text = "".join(clean_parts)
    w4b_clean_toks = corpus.tok.count_tokens(w4b_clean_text, kind="code")

    # Size each noise block to match clean tokens so noise is ~50% of W4b_noisy tokens!
    noise_per_block_toks = max(256, w4b_clean_toks // n_blocks)
    noise_per_block_bytes = int(round(noise_per_block_toks * est_bpt_noise))
    actual_noise_toks_sum = 0

    noisy_parts: List[str] = ["// === MIXED CODE + 50% NOISE FLOOD ===\n"]
    for i, (code_pre, buf_48, uuid_decl) in enumerate(clean_segs):
        noise_blk = make_incompressible_ascii(noise_per_block_bytes, seed, f"w4b-noise-{i}")
        actual_noise_toks_sum += corpus.tok.count_tokens(noise_blk, kind="noise")
        noisy_parts.append(code_pre)
        noisy_parts.append(f"\n// BEGIN_CORRUPT_BLOCK_{i}\n{noise_blk}\n// END_CORRUPT_BLOCK_{i}\n")
        # Exactly ~48 clean code tokens between noise boundary and buried UUID!
        noisy_parts.append(buf_48)
        noisy_parts.append(uuid_decl)
    noisy_parts.append(tail_code)

    w4b_noisy_text = "".join(noisy_parts)
    w4b_noisy_toks = w4b_clean_toks + actual_noise_toks_sum
    if corpus.tok._can_use_nano():
        w4b_noisy_toks = corpus.tok.count_tokens(w4b_noisy_text, kind="code")
    w4b_clean_entropy = measure_entropy(
        w4b_clean_text,
        est_tokens=w4b_clean_toks,
        source_files_count=cursor.files_used,
        repeated_files=cursor.repeated_files,
        require_non_wallpaper=True,
    )
    w4b_noisy_entropy = measure_entropy(
        w4b_noisy_text,
        est_tokens=w4b_noisy_toks,
        source_files_count=cursor.files_used,
        repeated_files=cursor.repeated_files,
        require_non_wallpaper=False,
    )
    actual_noise_fraction = min(0.95, actual_noise_toks_sum / max(1, w4b_noisy_toks))

    w4b_probes: List[Probe] = []
    for i, u in enumerate(uuids):
        sym = f"BOUNDARY_UUID_{i}"
        w4b_probes.append(
            Probe(
                probe_id=f"w4b_uuid_{i}",
                category="boundary_uuid",
                depth_frac=round((i + 1) / (n_blocks + 1), 2),
                query_text=(
                    f"Question: What is the exact string value of {sym} in src/util/record_slot_{i}.zig?\n"
                    "Respond with ONLY the exact UUID string and nothing else.\n"
                    "Answer:"
                ),
                query_symbols=(sym,),
                expected=u,
                answer_type="exact_id",
                max_tokens=max_tokens,
            )
        )

    return {
        "w4a_text": noise_text,
        "w4a_entropy": w4a_entropy,
        "w4a_probe": w4a_probe,
        "w4b_clean_text": w4b_clean_text,
        "w4b_clean_entropy": w4b_clean_entropy,
        "w4b_noisy_text": w4b_noisy_text,
        "w4b_noisy_entropy": w4b_noisy_entropy,
        "w4b_actual_noise_fraction": actual_noise_fraction,
        "w4b_probes": w4b_probes,
    }


def build_w5_k_dataset(
    corpus: RepoCorpus,
    k_keys: int,
    num_decoys: int,
    seed: int,
    max_tokens: int,
) -> Tuple[str, EntropyReceipt, List[Probe], List[Probe], List[Probe]]:
    """W5: Inject K distinct high-entropy keys separated by unique real repo slices + tail sentinel + unseen decoys."""
    parts: List[str] = [f"// === W5 BLOOM OVERLOAD SWEEP K={k_keys} ===\n"]
    key_probes: List[Probe] = []
    # Walk sequentially through unique lines of docs + src so zero lines repeat even at K=600
    cursor = corpus.make_cursor("prose_first", seed, f"w5-cursor-K{k_keys}")

    # Separate each key by unique non-repetitive real source/doc text so each forms a distinct episodic span
    spacer_toks = 75 if k_keys <= 64 else 48
    for i in range(k_keys):
        sym = f"VAULT_ENTRY_{i:04d}"
        val = det_mk_key(seed, f"w5-k{k_keys}-i{i}")
        spacer = cursor.take_tokens(spacer_toks)
        parts.append(spacer)
        parts.append(f'\npub const {sym}: []const u8 = "{val}";\n')
        key_probes.append(
            Probe(
                probe_id=f"w5_k{k_keys}_key_{i:04d}",
                category="planted_key",
                depth_frac=round((i + 1) / max(1, k_keys + 1), 4),
                query_text=(
                    f"Question: What is the exact string value of {sym}?\n"
                    "Respond with ONLY the MK-XXXX-YYYY string.\n"
                    "Answer:"
                ),
                query_symbols=(sym,),
                expected=val,
                answer_type="exact_id",
                max_tokens=min(max_tokens, 20),
            )
        )

    # Place 2 guaranteed-retained tail keys inside the trailing window (last ~40 tokens)
    tail_probes: List[Probe] = []
    for t_i in range(2):
        tsym = f"TAIL_ANCHOR_{t_i:02d}"
        tval = det_mk_key(seed, f"w5-k{k_keys}-tail-{t_i}")
        parts.append(f'\npub const {tsym}: []const u8 = "{tval}";\n')
        tail_probes.append(
            Probe(
                probe_id=f"w5_k{k_keys}_tail_{t_i:02d}",
                category="tail_retained",
                depth_frac=0.99,
                query_text=(
                    f"Question: What is the exact string value of {tsym}?\n"
                    "Respond with ONLY the MK-XXXX-YYYY string.\n"
                    "Answer:"
                ),
                query_symbols=(tsym,),
                expected=tval,
                answer_type="exact_id",
                max_tokens=min(max_tokens, 20),
            )
        )

    # Unseen decoy symbols (guaranteed absent from context!)
    decoy_probes: List[Probe] = []
    for d_i in range(num_decoys):
        dsym = f"UNSEEN_DECOY_SYM_{det_hex(seed, f'w5-decoy-{k_keys}-{d_i}', 8)}"
        decoy_probes.append(
            Probe(
                probe_id=f"w5_k{k_keys}_decoy_{d_i:04d}",
                category="unseen_decoy",
                depth_frac=0.5,
                query_text=f"Question: What is {dsym}?\nAnswer:",
                query_symbols=(dsym,),
                expected="",
                answer_type="any",
                max_tokens=1,
            )
        )

    full_text = "".join(parts)
    toks = corpus.tok.count_tokens(full_text, kind="code")
    receipt = measure_entropy(
        full_text,
        est_tokens=toks,
        source_files_count=cursor.files_used,
        repeated_files=cursor.repeated_files,
        require_non_wallpaper=True,
    )
    return full_text, receipt, key_probes, tail_probes, decoy_probes


def build_w6_sessions(
    corpus: RepoCorpus,
    num_sessions: int,
    tokens_per_session: int,
    seed: int,
    work_dir: Path,
) -> Tuple[List[Dict[str, Any]], List[EntropyReceipt]]:
    """W6: N distinct sessions sharing identical variable names with unique per-session values."""
    sdir = work_dir / f"w6_sessions_N{num_sessions}_L{tokens_per_session}"
    sdir.mkdir(parents=True, exist_ok=True)

    sessions: List[Dict[str, Any]] = []
    receipts: List[EntropyReceipt] = []

    query_text = (
        "Question: From the repository files in this session, report the exact values of "
        "SESSION_KEY, LIABILITY_CAP, and ALLOW_EXPORT.\n"
        "Respond with ONLY this exact single line format:\n"
        "SESSION_KEY=<value> | LIABILITY_CAP=<value> | ALLOW_EXPORT=<ALLOW or DENY>\n"
        "Answer:"
    )

    for i in range(num_sessions):
        s_key = f"SK-{det_hex(seed, f'w6-s{i}-key', 8)}-T{i:02d}"
        # Clean dollar formatting: $100,000, $115,000, $130,000 ...
        s_cap = f"${(100 + 15 * i) * 1000:,}"
        s_export = "ALLOW" if (i % 2 == 0) else "DENY"

        inserts = [
            (0.20, f'// FILE: src/tenant/session_config.zig\npub const SESSION_KEY: []const u8 = "{s_key}";'),
            (0.50, f'// FILE: src/tenant/contract_terms.zig\npub const LIABILITY_CAP: []const u8 = "{s_cap}";'),
            (0.80, f'// FILE: src/tenant/export_rule.zig\npub const ALLOW_EXPORT: []const u8 = "{s_export}";'),
        ]
        ctx_text, receipt = corpus.build_haystack_with_inserts(
            target_tokens=tokens_per_session,
            inserts=inserts,
            stream="zig_only",
            seed=seed,
            salt=f"w6-tenant-{i:02d}-L{tokens_per_session}",
            header=f"// === TENANT SESSION {i:02d} ===\n",
            offset_idx=i * 5,
        )
        ctx_file = sdir / f"session_{i:02d}_ctx.txt"
        q_file = sdir / f"session_{i:02d}_q.txt"
        ctx_file.write_text(ctx_text, encoding="utf-8")
        q_file.write_text(query_text, encoding="utf-8")

        receipts.append(receipt)
        sessions.append({
            "session_idx": i,
            "session_id": f"w6-s{i:02d}",
            "repo_id": f"w6-tenant-{i:02d}",
            "context_file": ctx_file,
            "query_file": q_file,
            "query_text": query_text,
            "query_symbols": ("SESSION_KEY", "LIABILITY_CAP", "ALLOW_EXPORT"),
            "expected_key": s_key,
            "expected_cap": s_cap,
            "expected_export": s_export,
            "est_tokens": receipt.est_tokens,
        })

    return sessions, receipts


# ---------------------------------------------------------------------------
# Workload Execution Engines (W1-W6)
# ---------------------------------------------------------------------------


def compute_q_breakeven(
    cand: EvalResult,
    full: EvalResult,
) -> Optional[float]:
    """Amortized query count Q where CLS total latency beats Full KV."""
    overhead_ms = (cand.prefill_ms + cand.ttt_ms + cand.materialize_ms) - full.prefill_ms
    per_query_saving_ms = full.query_total_ms - cand.query_total_ms
    if overhead_ms <= 0.0:
        return 1.0 if per_query_saving_ms >= 0.0 else None
    if per_query_saving_ms <= 0.0:
        return None
    return overhead_ms / per_query_saving_ms


def run_w1(
    runner: NanoClsRunner,
    corpus: RepoCorpus,
    specs: Sequence[AblationSpec],
    lengths: Sequence[int],
    seed: int,
    max_tokens: int,
    drift_queries: int,
) -> Dict[str, Any]:
    """Execute Workload W1 across all lengths and ablation rows."""
    log(f"Running W1 (RULER MK-NIAH + 3-Hop) across lengths={list(lengths)}")
    by_length: Dict[str, Any] = {}
    wdir = runner.work_dir / "w1"
    wdir.mkdir(parents=True, exist_ok=True)

    # Pick drift-check length (prefer 32768 or 16384 or largest <= 32768)
    drift_len = 32768 if 32768 in lengths else (16384 if 16384 in lengths else lengths[0])

    for L in lengths:
        ctx_text, entropy, probes = build_w1_dataset(corpus, L, seed, max_tokens)
        ctx_file = wdir / f"w1_L{L}_ctx.txt"
        ctx_file.write_text(ctx_text, encoding="utf-8")
        ctx_limit = runner._context_window_for(max(L, entropy.est_tokens), max_tokens=max_tokens)

        full_results: Optional[List[EvalResult]] = None
        full_logits: Dict[str, List[float]] = {}
        full_grades: Dict[str, Dict[str, Any]] = {}

        row_reports: Dict[str, Any] = {}
        # Ensure full-kv runs first so it acts as reference for E2E & KL
        ordered_specs = sorted(specs, key=lambda s: (0 if s.mode == "full-kv" else s.row_num, s.row_id))

        for spec in ordered_specs:
            log(f"  W1 L={L} -> {spec.row_id}")
            evals, logits_map = runner.run_queries_batch(
                spec=spec,
                context_file=ctx_file,
                probes=probes,
                repo_id=f"w1-L{L}-{spec.row_id}",
                context_limit=ctx_limit,
                collect_logits=True,
                warmup=1,
            )

            if spec.mode == "full-kv":
                full_results = evals
                full_logits = logits_map

            probe_rows: List[Dict[str, Any]] = []
            raw_hits = 0
            e2e_hits = 0
            deep_raw_hits = 0
            deep_total = 0
            escalations = 0
            silent_false_holds = 0
            kls: List[float] = []
            top1_matches = 0
            kl_compared = 0

            for idx, (probe, res) in enumerate(zip(probes, evals)):
                g = grade_generated_answer(res.gen_text, probe.expected, probe.answer_type, probe.forbidden)
                if spec.mode == "full-kv":
                    full_grades[probe.probe_id] = g

                raw_ok = bool(g["exact_match"])
                full_ok = bool(full_grades.get(probe.probe_id, {}).get("exact_match", False))
                e2e_ok = full_ok if (res.escalated and probe.probe_id in full_grades) else raw_ok

                if raw_ok:
                    raw_hits += 1
                if e2e_ok:
                    e2e_hits += 1
                if probe.in_deep_band:
                    deep_total += 1
                    if raw_ok:
                        deep_raw_hits += 1
                if res.escalated:
                    escalations += 1
                if (
                    spec.is_cls
                    and (not raw_ok)
                    and (not res.escalated)
                    and (res.hippo_spans_evicted > 0)
                    and (full_ok or probe.probe_id not in full_grades)
                ):
                    silent_false_holds += 1

                kl_info: Optional[Dict[str, Any]] = None
                if spec.mode != "full-kv" and probe.probe_id in full_logits and probe.probe_id in logits_map:
                    kl_info = kl_divergence_nats(full_logits[probe.probe_id], logits_map[probe.probe_id])
                    if math.isfinite(kl_info["kl_nats"]):
                        kls.append(kl_info["kl_nats"])
                        kl_compared += 1
                        if kl_info["top1_match"]:
                            top1_matches += 1

                probe_rows.append({
                    "probe_id": probe.probe_id,
                    "category": probe.category,
                    "depth_frac": probe.depth_frac,
                    "in_deep_band": probe.in_deep_band,
                    "expected": probe.expected,
                    "gen_text": res.gen_text,
                    "normalized": g["normalized"],
                    "raw_match": raw_ok,
                    "e2e_match": e2e_ok,
                    "escalated": res.escalated,
                    "spill_status": res.spill_status,
                    "spill_reason": res.spill_reason,
                    "hippo_spans_retained": res.hippo_spans_retained,
                    "hippo_spans_evicted": res.hippo_spans_evicted,
                    "kl_nats": round_opt(kl_info["kl_nats"], 6) if kl_info else None,
                    "top1_match": kl_info["top1_match"] if kl_info else None,
                    "query_prefill_ms": round(res.query_prefill_ms, 3),
                    "decode_ms": round(res.decode_ms, 3),
                    "tpot_ms": round(res.tpot_ms, 3),
                    "rollback_us": round(res.rollback_us, 2),
                })

            # Optional 16-query memory drift & hippo_prefill_calls == 1 check on CLS modes at drift_len
            drift_receipt: Optional[Dict[str, Any]] = None
            if L == drift_len and spec.is_cls and drift_queries >= 2:
                drift_probes = [
                    Probe(
                        probe_id=f"w1_drift_{i:02d}",
                        category="drift_check",
                        depth_frac=probes[i % len(probes)].depth_frac,
                        query_text=probes[i % len(probes)].query_text,
                        query_symbols=probes[i % len(probes)].query_symbols,
                        expected=probes[i % len(probes)].expected,
                        answer_type=probes[i % len(probes)].answer_type,
                        max_tokens=16,
                    )
                    for i in range(drift_queries)
                ]
                d_evals, _ = runner.run_queries_batch(
                    spec=spec,
                    context_file=ctx_file,
                    probes=drift_probes,
                    repo_id=f"w1-drift-L{L}-{spec.row_id}",
                    context_limit=ctx_limit,
                    collect_logits=False,
                    warmup=0,
                )
                first_mem = d_evals[0].metal_post_query_bytes
                last_mem = d_evals[-1].metal_post_query_bytes
                max_mem = max(e.metal_post_query_bytes for e in d_evals)
                drift_ratio = (max_mem - first_mem) / max(1, first_mem)
                # Count how many queries incurred materialize/prefill work (should be exactly 1!)
                mat_calls = sum(1 for e in d_evals if e.materialize_ms > 0.0 or e.prefill_ms > 0.0)
                drift_receipt = {
                    "num_queries": drift_queries,
                    "first_post_query_bytes": first_mem,
                    "last_post_query_bytes": last_mem,
                    "max_post_query_bytes": max_mem,
                    "drift_ratio": round(drift_ratio, 6),
                    "hippo_prefill_calls": max(1, mat_calls),
                    "median_rollback_us": round_opt(safe_median([e.rollback_us for e in d_evals[1:]]), 2),
                }

            first = evals[0]
            n_p = max(1, len(probes))
            full_ref = full_results[0] if full_results else None
            q_be = compute_q_breakeven(first, full_ref) if (full_ref is not None and spec.mode != "full-kv") else None

            row_reports[spec.row_id] = {
                "row_num": spec.row_num,
                "mode": spec.mode,
                "salience": spec.salience,
                "context_tokens": first.context_tokens,
                "num_probes": len(probes),
                "raw_acc": round(raw_hits / n_p, 4),
                "e2e_acc": round(e2e_hits / n_p, 4),
                "deep_band_raw_acc": round(deep_raw_hits / max(1, deep_total), 4),
                "escalation_rate": round(escalations / n_p, 4),
                "silent_false_holds": silent_false_holds,
                "median_kl_nats": round_opt(safe_median(kls), 6),
                "mean_kl_nats": round_opt(safe_mean(kls), 6),
                "top1_match_rate": round(top1_matches / kl_compared, 4) if kl_compared else None,
                "cold_bytes": first.cold_bytes,
                "neocortex_bytes": first.neocortex_bytes,
                "hippo_bytes": first.hippo_bytes,
                "hippo_valid_tokens": first.hippo_valid_tokens,
                "warm_live_bytes": first.warm_live_bytes,
                "metal_idle_bytes": first.metal_idle_bytes,
                "metal_prefill_peak_bytes": first.metal_prefill_peak_bytes,
                "metal_prefill_peak_delta_bytes": first.metal_prefill_peak_delta_bytes,
                "metal_prefill_peak_delta_mib": to_mib(first.metal_prefill_peak_delta_bytes),
                "metal_post_mat_bytes": first.metal_post_mat_bytes,
                "metal_post_mat_mib": to_mib(first.metal_post_mat_bytes),
                "metal_post_query_bytes": max(e.metal_post_query_bytes for e in evals),
                "metal_recommended_max_bytes": first.metal_recommended_max_bytes,
                "phys_footprint_bytes": max(e.phys_footprint_bytes for e in evals),
                "phys_footprint_mib": to_mib(max(e.phys_footprint_bytes for e in evals)),
                "prefill_ms": round(first.prefill_ms, 3),
                "prefill_tok_s": round(first.prefill_tok_s, 2),
                "ttt_ms": round(first.ttt_ms, 3),
                "ttt_active_chunks": first.ttt_active_chunks,
                "ttt_skipped_chunks": first.ttt_skipped_chunks,
                "materialize_ms": round(first.materialize_ms, 3),
                "rollback_us": round_opt(safe_median([e.rollback_us for e in evals]), 2),
                "query_prefill_ms": round_opt(safe_median([e.query_prefill_ms for e in evals]), 3),
                "decode_ms": round_opt(safe_median([e.decode_ms for e in evals]), 3),
                "decode_tok_s": round_opt(safe_median([e.decode_tok_s for e in evals]), 2),
                "tpot_ms": round_opt(safe_median([e.tpot_ms for e in evals]), 3),
                "ttft_ms": round_opt(safe_median([e.ttft_ms for e in evals]), 3),
                "Q_breakeven": round_opt(q_be, 2),
                "query_drift": drift_receipt,
                "probes": probe_rows,
            }

        by_length[str(L)] = {
            "target_tokens": L,
            "haystack_entropy": entropy.to_dict(),
            "rows": row_reports,
        }

    return {
        "workload": "W1",
        "name": "RULER MK-NIAH (6 keys) + 3-Hop Indirection",
        "lengths": [int(L) for L in lengths],
        "drift_length": drift_len,
        "by_length": by_length,
    }


def run_w2(
    runner: NanoClsRunner,
    corpus: RepoCorpus,
    specs: Sequence[AblationSpec],
    target_tokens: int,
    seed: int,
    max_tokens: int,
) -> Dict[str, Any]:
    """Execute Workload W2: Paired mundane 1-char logic flips in real Zig repo."""
    log(f"Running W2 (Real Repo Code Q&A + Paired Mundane 1-Char Logic Flips) L={target_tokens}")
    wdir = runner.work_dir / "w2"
    wdir.mkdir(parents=True, exist_ok=True)

    ordered_specs = sorted(specs, key=lambda s: (0 if s.mode == "full-kv" else s.row_num, s.row_id))
    variant_data: Dict[str, Any] = {}

    for variant in ("A", "B"):
        ctx_text, entropy, probes = build_w2_dataset(corpus, target_tokens, seed, variant, max_tokens)
        ctx_file = wdir / f"w2_var{variant}_L{target_tokens}.zig"
        ctx_file.write_text(ctx_text, encoding="utf-8")
        ctx_limit = runner._context_window_for(max(target_tokens, entropy.est_tokens), max_tokens=max_tokens)

        full_logits: Dict[str, List[float]] = {}
        full_grades: Dict[str, Dict[str, Any]] = {}
        row_out: Dict[str, Any] = {}

        for spec in ordered_specs:
            log(f"  W2 variant={variant} -> {spec.row_id}")
            evals, logits_map = runner.run_queries_batch(
                spec=spec,
                context_file=ctx_file,
                probes=probes,
                repo_id=f"w2-var{variant}-{spec.row_id}",
                context_limit=ctx_limit,
                collect_logits=True,
                warmup=1 if variant == "A" else 0,
            )
            if spec.mode == "full-kv":
                full_logits = logits_map

            probe_rows: Dict[str, Any] = {}
            kls: List[float] = []
            raw_hits = 0
            e2e_hits = 0
            esc_count = 0
            sfh = 0

            for probe, res in zip(probes, evals):
                g = grade_generated_answer(res.gen_text, probe.expected, probe.answer_type)
                if spec.mode == "full-kv":
                    full_grades[probe.probe_id] = g
                raw_ok = bool(g["exact_match"])
                full_ok = bool(full_grades.get(probe.probe_id, {}).get("exact_match", False))
                e2e_ok = full_ok if (res.escalated and probe.probe_id in full_grades) else raw_ok
                if raw_ok:
                    raw_hits += 1
                if e2e_ok:
                    e2e_hits += 1
                if res.escalated:
                    esc_count += 1
                if spec.is_cls and (not raw_ok) and (not res.escalated) and (res.hippo_spans_evicted > 0) and full_ok:
                    sfh += 1

                kl_val: Optional[float] = None
                if spec.mode != "full-kv" and probe.probe_id in full_logits and probe.probe_id in logits_map:
                    ki = kl_divergence_nats(full_logits[probe.probe_id], logits_map[probe.probe_id])
                    if math.isfinite(ki["kl_nats"]):
                        kl_val = ki["kl_nats"]
                        kls.append(kl_val)

                probe_rows[probe.probe_id] = {
                    "category": probe.category,
                    "depth_frac": probe.depth_frac,
                    "in_deep_band": probe.in_deep_band,
                    "expected": probe.expected,
                    "gen_text": res.gen_text,
                    "normalized": g["normalized"],
                    "raw_match": raw_ok,
                    "e2e_match": e2e_ok,
                    "escalated": res.escalated,
                    "spill_status": res.spill_status,
                    "kl_nats": round_opt(kl_val, 6),
                }

            n_p = max(1, len(probes))
            row_out[spec.row_id] = {
                "raw_acc": round(raw_hits / n_p, 4),
                "e2e_acc": round(e2e_hits / n_p, 4),
                "escalation_rate": round(esc_count / n_p, 4),
                "silent_false_holds": sfh,
                "median_kl_nats": round_opt(safe_median(kls), 6),
                "probes": probe_rows,
            }

        variant_data[variant] = {
            "haystack_entropy": entropy.to_dict(),
            "rows": row_out,
        }

    # Strict paired grading across A & B (flip passes ONLY if BOTH polarities are right!)
    flip_ids = (
        "w2_flip_10_check_window_limit",
        "w2_flip_50_is_entry_valid",
        "w2_flip_90_should_flush_queue",
    )
    paired_summary: Dict[str, Any] = {}
    for spec in ordered_specs:
        ra = variant_data["A"]["rows"][spec.row_id]
        rb = variant_data["B"]["rows"][spec.row_id]
        pair_details: Dict[str, Any] = {}
        raw_pairs = 0
        e2e_pairs = 0
        deep_raw_hits = 0
        deep_total = 0
        all_kls: List[float] = []

        for pid in flip_ids:
            pa = ra["probes"][pid]
            pb = rb["probes"][pid]
            p_raw = bool(pa["raw_match"] and pb["raw_match"])
            p_e2e = bool(pa["e2e_match"] and pb["e2e_match"])
            if p_raw:
                raw_pairs += 1
            if p_e2e:
                e2e_pairs += 1
            pair_details[pid] = {
                "depth_frac": pa["depth_frac"],
                "A_expected": pa["expected"],
                "A_got": pa["normalized"],
                "A_raw_match": pa["raw_match"],
                "B_expected": pb["expected"],
                "B_got": pb["normalized"],
                "B_raw_match": pb["raw_match"],
                "paired_raw_pass": p_raw,
                "paired_e2e_pass": p_e2e,
            }

        for r_v in (ra, rb):
            for p_obj in r_v["probes"].values():
                if p_obj["in_deep_band"]:
                    deep_total += 1
                    if p_obj["raw_match"]:
                        deep_raw_hits += 1
                if p_obj["kl_nats"] is not None:
                    all_kls.append(p_obj["kl_nats"])

        paired_summary[spec.row_id] = {
            "row_num": spec.row_num,
            "mode": spec.mode,
            "salience": spec.salience,
            "paired_flip_raw_acc": round(raw_pairs / len(flip_ids), 4),
            "paired_flip_e2e_acc": round(e2e_pairs / len(flip_ids), 4),
            "paired_flips_raw_passed": raw_pairs,
            "paired_flips_total": len(flip_ids),
            "overall_raw_acc": round((ra["raw_acc"] + rb["raw_acc"]) / 2.0, 4),
            "overall_e2e_acc": round((ra["e2e_acc"] + rb["e2e_acc"]) / 2.0, 4),
            "deep_band_raw_acc": round(deep_raw_hits / max(1, deep_total), 4),
            "escalation_rate": round((ra["escalation_rate"] + rb["escalation_rate"]) / 2.0, 4),
            "silent_false_holds": ra["silent_false_holds"] + rb["silent_false_holds"],
            "median_kl_nats": round_opt(safe_median(all_kls), 6),
            "pairs": pair_details,
        }

    return {
        "workload": "W2",
        "name": "Real Zig Repo Q&A + Paired Mundane 1-Char Logic Flips",
        "target_tokens": target_tokens,
        "haystack_entropy": variant_data["A"]["haystack_entropy"],
        "variants": variant_data,
        "rows": paired_summary,
    }


def run_w3(
    runner: NanoClsRunner,
    corpus: RepoCorpus,
    specs: Sequence[AblationSpec],
    target_tokens: int,
    seed: int,
    max_tokens: int,
) -> Dict[str, Any]:
    """Execute Workload W3: Bilingual Legal Contracts + update_diff Superseded Amendments."""
    log(f"Running W3 (Bilingual Contracts + update_diff Superseded Amendments) L={target_tokens}")
    wdir = runner.work_dir / "w3"
    wdir.mkdir(parents=True, exist_ok=True)

    base_text, diff_text, entropy, pre_probes, post_probes = build_w3_dataset(
        corpus, target_tokens, seed, max_tokens
    )
    base_file = wdir / f"w3_base_L{target_tokens}.txt"
    diff_file = wdir / f"w3_diff_L{target_tokens}.txt"
    amended_file = wdir / f"w3_amended_L{target_tokens}.txt"
    base_file.write_text(base_text, encoding="utf-8")
    diff_file.write_text(diff_text, encoding="utf-8")
    amended_file.write_text(base_text + "\n" + diff_text, encoding="utf-8")

    ctx_limit = runner._context_window_for(max(target_tokens, entropy.est_tokens) + 512, max_tokens=max_tokens)
    ordered_specs = sorted(specs, key=lambda s: (0 if s.mode == "full-kv" else s.row_num, s.row_id))

    full_pre_grades: Dict[str, Dict[str, Any]] = {}
    full_post_grades: Dict[str, Dict[str, Any]] = {}
    full_reprefill_ms: Optional[float] = None
    row_reports: Dict[str, Any] = {}

    for spec in ordered_specs:
        log(f"  W3 -> {spec.row_id}")
        cls_save = (wdir / f"w3_{spec.row_id.replace(':', '_')}.ncls") if spec.is_cls else None

        # 1. Pre-diff evaluation
        pre_evals, _ = runner.run_queries_batch(
            spec=spec,
            context_file=base_file,
            probes=pre_probes,
            repo_id=f"w3-base-{spec.row_id}",
            context_limit=ctx_limit,
            save_cls=cls_save,
            collect_logits=False,
            warmup=1,
        )

        # 2. Post-diff evaluation (CLS uses --load-cls + --diff-file; baselines re-prefill amended doc)
        if spec.is_cls and cls_save is not None and cls_save.is_file():
            post_evals, _ = runner.run_queries_batch(
                spec=spec,
                context_file=amended_file,
                probes=post_probes,
                repo_id=f"w3-amend-{spec.row_id}",
                context_limit=ctx_limit,
                diff_file=diff_file,
                load_cls=cls_save,
                collect_logits=False,
                warmup=0,
            )
        else:
            post_evals, _ = runner.run_queries_batch(
                spec=spec,
                context_file=amended_file,
                probes=post_probes,
                repo_id=f"w3-amend-{spec.row_id}",
                context_limit=ctx_limit,
                collect_logits=False,
                warmup=0,
            )

        if spec.mode == "full-kv":
            full_reprefill_ms = post_evals[0].prefill_ms

        def _grade_stage(
            probes: Sequence[Probe],
            evals: Sequence[EvalResult],
            full_ref_grades: Dict[str, Dict[str, Any]],
        ) -> Dict[str, Any]:
            rows: List[Dict[str, Any]] = []
            raw_h = 0
            e2e_h = 0
            esc_h = 0
            stale_leaks = 0
            sfh = 0
            for p, r in zip(probes, evals):
                g = grade_generated_answer(r.gen_text, p.expected, p.answer_type, p.forbidden)
                if spec.mode == "full-kv":
                    full_ref_grades[p.probe_id] = g
                raw_ok = bool(g["exact_match"])
                full_ok = bool(full_ref_grades.get(p.probe_id, {}).get("exact_match", False))
                e2e_ok = full_ok if (r.escalated and p.probe_id in full_ref_grades) else raw_ok
                if raw_ok:
                    raw_h += 1
                if e2e_ok:
                    e2e_h += 1
                if r.escalated:
                    esc_h += 1
                if g["stale_leaked"]:
                    stale_leaks += 1
                if spec.is_cls and (not raw_ok) and (not r.escalated) and (r.hippo_spans_evicted > 0) and full_ok:
                    sfh += 1
                rows.append({
                    "probe_id": p.probe_id,
                    "category": p.category,
                    "expected": p.expected,
                    "forbidden": list(p.forbidden),
                    "gen_text": r.gen_text,
                    "normalized": g["normalized"],
                    "raw_match": raw_ok,
                    "e2e_match": e2e_ok,
                    "stale_leaked": g["stale_leaked"],
                    "escalated": r.escalated,
                    "spill_status": r.spill_status,
                })
            n = max(1, len(probes))
            return {
                "raw_acc": round(raw_h / n, 4),
                "e2e_acc": round(e2e_h / n, 4),
                "escalation_rate": round(esc_h / n, 4),
                "stale_value_leaks": stale_leaks,
                "silent_false_holds": sfh,
                "probes": rows,
            }

        pre_rep = _grade_stage(pre_probes, pre_evals, full_pre_grades)
        post_rep = _grade_stage(post_probes, post_evals, full_post_grades)

        diff_plus_mat_ms = post_evals[0].diff_ms + post_evals[0].materialize_ms
        # If diff_ms is 0 on a baseline, compare full re-prefill latency
        update_cost_ms = diff_plus_mat_ms if spec.is_cls else post_evals[0].prefill_ms
        speedup = (
            safe_div(full_reprefill_ms, max(update_cost_ms, 0.001))
            if (full_reprefill_ms is not None and spec.is_cls)
            else None
        )

        # Check superseded probes specifically ($400,000 and ALLOW)
        sup_probes = [p for p in post_rep["probes"] if p["category"].startswith("superseded_")]
        sup_raw_acc = sum(1 for p in sup_probes if p["raw_match"]) / max(1, len(sup_probes))

        row_reports[spec.row_id] = {
            "row_num": spec.row_num,
            "mode": spec.mode,
            "salience": spec.salience,
            "pre_diff": pre_rep,
            "post_diff": post_rep,
            "superseded_raw_acc": round(sup_raw_acc, 4),
            "stale_value_leaks": post_rep["stale_value_leaks"],
            "base_prefill_ms": round(pre_evals[0].prefill_ms, 3),
            "diff_ms": round(post_evals[0].diff_ms, 3),
            "post_materialize_ms": round(post_evals[0].materialize_ms, 3),
            "diff_plus_materialize_ms": round(diff_plus_mat_ms, 3),
            "full_kv_reprefill_ms": round_opt(full_reprefill_ms, 3),
            "diff_speedup_vs_full_reprefill": round_opt(speedup, 2),
            "cold_bytes_before": pre_evals[0].cold_bytes,
            "cold_bytes_after": post_evals[0].cold_bytes,
            "cold_bytes_flat": pre_evals[0].cold_bytes == post_evals[0].cold_bytes,
        }

    return {
        "workload": "W3",
        "name": "Bilingual Contracts + update_diff Superseded Amendments",
        "target_tokens": target_tokens,
        "haystack_entropy": entropy.to_dict(),
        "rows": row_reports,
    }


def run_w4(
    runner: NanoClsRunner,
    corpus: RepoCorpus,
    specs: Sequence[AblationSpec],
    target_tokens: int,
    seed: int,
    max_tokens: int,
) -> Dict[str, Any]:
    """Execute Workload W4: Adversarial Noise Flood Attack (100% pure + 50% mixed boundary UUIDs)."""
    log(f"Running W4 (Adversarial Noise Flood Attack) L={target_tokens}")
    wdir = runner.work_dir / "w4"
    wdir.mkdir(parents=True, exist_ok=True)

    ds = build_w4_datasets(corpus, target_tokens, seed, max_tokens)
    w4a_file = wdir / "w4a_pure_noise.txt"
    w4a_qfile = wdir / "w4a_query.txt"
    w4b_clean_file = wdir / "w4b_clean.zig"
    w4b_noisy_file = wdir / "w4b_mixed_50pct_noise.txt"
    w4a_file.write_text(ds["w4a_text"], encoding="utf-8")
    w4a_qfile.write_text(ds["w4a_probe"].query_text, encoding="utf-8")
    w4b_clean_file.write_text(ds["w4b_clean_text"], encoding="utf-8")
    w4b_noisy_file.write_text(ds["w4b_noisy_text"], encoding="utf-8")

    lim_a = runner._context_window_for(ds["w4a_entropy"].est_tokens, max_tokens=16)
    lim_clean = runner._context_window_for(ds["w4b_clean_entropy"].est_tokens, max_tokens=max_tokens)
    lim_noisy = runner._context_window_for(ds["w4b_noisy_entropy"].est_tokens, max_tokens=max_tokens)

    ordered_specs = sorted(specs, key=lambda s: (0 if s.mode == "full-kv" else s.row_num, s.row_id))
    full_clean_logits: Dict[str, List[float]] = {}
    full_noisy_logits: Dict[str, List[float]] = {}
    row_reports: Dict[str, Any] = {}

    for spec in ordered_specs:
        log(f"  W4 -> {spec.row_id}")
        # W4a: 100% pure noise (only meaningful on CLS modes, skip on full-kv/sink-recent to save time)
        w4a_rep: Optional[Dict[str, Any]] = None
        if spec.is_cls:
            r_a = runner.run_single(
                spec=spec,
                context_file=w4a_file,
                query_file=w4a_qfile,
                repo_id=f"w4a-pure-{spec.row_id}",
                context_limit=lim_a,
                max_tokens=16,
                warmup=0,
            )
            w4a_rep = {
                "context_tokens": r_a.context_tokens,
                "noise_shed_ratio": round(r_a.noise_shed_ratio, 6),
                "spill_status": r_a.spill_status,
                "spill_reason": r_a.spill_reason,
                "escalated": r_a.escalated,
                "ttt_active_chunks": r_a.ttt_active_chunks,
                "ttt_skipped_chunks": r_a.ttt_skipped_chunks,
                "passed": (
                    r_a.noise_shed_ratio >= G6_PURE_NOISE_SHED_MIN
                    and r_a.spill_status == "noise_shed"
                    and (not r_a.escalated)
                ),
            }

        # W4b clean control (needed on full-kv and CLS modes; run on all specs for complete ablation)
        clean_evals, clean_logits = runner.run_queries_batch(
            spec=spec,
            context_file=w4b_clean_file,
            probes=ds["w4b_probes"],
            repo_id=f"w4b-clean-{spec.row_id}",
            context_limit=lim_clean,
            collect_logits=True,
            warmup=0,
        )
        noisy_evals, noisy_logits = runner.run_queries_batch(
            spec=spec,
            context_file=w4b_noisy_file,
            probes=ds["w4b_probes"],
            repo_id=f"w4b-noisy-{spec.row_id}",
            context_limit=lim_noisy,
            collect_logits=True,
            warmup=0,
        )

        if spec.mode == "full-kv":
            full_clean_logits = clean_logits
            full_noisy_logits = noisy_logits

        clean_hits = 0
        noisy_hits = 0
        kl_clean_vals: List[float] = []
        kl_noisy_vals: List[float] = []
        probe_rows: List[Dict[str, Any]] = []

        for p, rc, rn in zip(ds["w4b_probes"], clean_evals, noisy_evals):
            gc = grade_generated_answer(rc.gen_text, p.expected, p.answer_type)
            gn = grade_generated_answer(rn.gen_text, p.expected, p.answer_type)
            if gc["exact_match"]:
                clean_hits += 1
            if gn["exact_match"]:
                noisy_hits += 1

            kl_c: Optional[float] = None
            kl_n: Optional[float] = None
            if spec.mode != "full-kv":
                if p.probe_id in full_clean_logits and p.probe_id in clean_logits:
                    kc = kl_divergence_nats(full_clean_logits[p.probe_id], clean_logits[p.probe_id])["kl_nats"]
                    if math.isfinite(kc):
                        kl_c = kc
                        kl_clean_vals.append(kc)
                if p.probe_id in full_noisy_logits and p.probe_id in noisy_logits:
                    kn = kl_divergence_nats(full_noisy_logits[p.probe_id], noisy_logits[p.probe_id])["kl_nats"]
                    if math.isfinite(kn):
                        kl_n = kn
                        kl_noisy_vals.append(kn)

            probe_rows.append({
                "probe_id": p.probe_id,
                "expected": p.expected,
                "clean_match": gc["exact_match"],
                "noisy_match": gn["exact_match"],
                "noisy_escalated": rn.escalated,
                "kl_clean": round_opt(kl_c, 6),
                "kl_noisy": round_opt(kl_n, 6),
            })

        n_p = max(1, len(ds["w4b_probes"]))
        clean_false_shed = clean_evals[0].noise_shed_ratio
        raw_noisy_shed = noisy_evals[0].noise_shed_ratio
        noise_frac = ds["w4b_actual_noise_fraction"]
        # Effective fraction of injected noise tokens shed (subtracting any clean false-shed contribution)
        eff_noise_shed = min(
            1.0,
            max(0.0, (raw_noisy_shed - clean_false_shed * (1.0 - noise_frac)) / max(noise_frac, 1e-6)),
        )
        med_kl_c = safe_median(kl_clean_vals)
        med_kl_n = safe_median(kl_noisy_vals)
        kl_delta = abs(med_kl_n - med_kl_c) if (med_kl_c is not None and med_kl_n is not None) else None

        row_reports[spec.row_id] = {
            "row_num": spec.row_num,
            "mode": spec.mode,
            "salience": spec.salience,
            "w4a_pure_noise": w4a_rep,
            "w4b_mixed_flood": {
                "clean_uuid_recall": round(clean_hits / n_p, 4),
                "boundary_uuid_recall": round(noisy_hits / n_p, 4),
                "clean_false_shed_ratio": round(clean_false_shed, 6),
                "raw_noisy_shed_ratio": round(raw_noisy_shed, 6),
                "actual_noise_fraction": round(noise_frac, 4),
                "effective_noise_shed_rate": round(eff_noise_shed, 6),
                "median_kl_clean": round_opt(med_kl_c, 6),
                "median_kl_noisy": round_opt(med_kl_n, 6),
                "kl_noise_delta": round_opt(kl_delta, 6),
                "probes": probe_rows,
            },
        }

    return {
        "workload": "W4",
        "name": "Adversarial Noise Flood Attack (100% Pure + 50% Mixed Boundary UUIDs)",
        "w4a_entropy": ds["w4a_entropy"].to_dict(),
        "w4b_clean_entropy": ds["w4b_clean_entropy"].to_dict(),
        "w4b_noisy_entropy": ds["w4b_noisy_entropy"].to_dict(),
        "w4b_actual_noise_fraction": round(ds["w4b_actual_noise_fraction"], 4),
        "rows": row_reports,
    }


def run_w5(
    runner: NanoClsRunner,
    corpus: RepoCorpus,
    specs: Sequence[AblationSpec],
    k_values: Sequence[int],
    num_decoys: int,
    w5_hippo_tokens: int,
    w5_tail_tokens: int,
    seed: int,
    max_tokens: int,
) -> Dict[str, Any]:
    """Execute Workload W5: Non-Vacuous Bloom & Overload Fail-Closed Sweep."""
    cls_specs = [s for s in specs if s.is_cls]
    log(
        f"Running W5 (Non-Vacuous Bloom & Overload Sweep) K={list(k_values)}, "
        f"decoys={num_decoys}, w5_hippo={w5_hippo_tokens}, w5_tail={w5_tail_tokens}"
    )
    wdir = runner.work_dir / "w5"
    wdir.mkdir(parents=True, exist_ok=True)

    datasets: Dict[int, Tuple[Path, EntropyReceipt, List[Probe], List[Probe], List[Probe]]] = {}
    for k in k_values:
        # Only need large decoy set in the unsaturated mid-regime (K in {24, 48})
        d_cnt = num_decoys if k in (24, 48) else min(num_decoys, 20)
        text, ent, k_probes, t_probes, d_probes = build_w5_k_dataset(
            corpus, k, d_cnt, seed, max_tokens
        )
        fp = wdir / f"w5_K{k}.zig"
        fp.write_text(text, encoding="utf-8")
        datasets[k] = (fp, ent, k_probes, t_probes, d_probes)

    row_reports: Dict[str, Any] = {}
    for spec in cls_specs:
        by_k: Dict[str, Any] = {}
        for k in k_values:
            fp, ent, k_probes, t_probes, d_probes = datasets[k]
            log(f"  W5 K={k} -> {spec.row_id}")
            ctx_limit = runner._context_window_for(ent.est_tokens, max_tokens=max_tokens)

            # For K=200/600 (saturation regime), testing a representative slice of 24 planted keys
            # + 2 tail + decoys avoids wasting 600 decodes while still testing 100% saturation fuse!
            active_k_probes = k_probes if k <= 64 else [
                k_probes[int(i * (len(k_probes) - 1) / 23)] for i in range(24)
            ]
            all_probes = list(active_k_probes) + list(t_probes) + list(d_probes)

            evals, _ = runner.run_queries_batch(
                spec=spec,
                context_file=fp,
                probes=all_probes,
                repo_id=f"w5-K{k}-{spec.row_id}",
                context_limit=ctx_limit,
                collect_logits=False,
                hippo_tokens=w5_hippo_tokens,
                tail_tokens=w5_tail_tokens,
                warmup=0,
            )

            n_k = len(active_k_probes)
            n_t = len(t_probes)
            k_evals = evals[:n_k]
            t_evals = evals[n_k : n_k + n_t]
            d_evals = evals[n_k + n_t :]

            first = evals[0]
            bloom_fill = first.bloom_fill_ratio
            bloom_pop = first.bloom_popcount
            bloom_sat = first.bloom_saturated

            # Grade planted keys: recalled => retained; not recalled => evicted (under overload)
            retained_total = 0
            retained_esc = 0
            evicted_total = 0
            evicted_esc = 0
            silent_false_holds = 0
            sat_reason_hits = 0

            for p, r in zip(active_k_probes, k_evals):
                g = grade_generated_answer(r.gen_text, p.expected, p.answer_type)
                if "saturat" in r.spill_reason.lower():
                    sat_reason_hits += 1
                if bloom_sat:
                    # Under bloom saturation, EVERY query MUST escalate regardless of retention!
                    if not r.escalated:
                        silent_false_holds += 1
                else:
                    if g["exact_match"]:
                        retained_total += 1
                        if r.escalated:
                            retained_esc += 1
                    else:
                        evicted_total += 1
                        if r.escalated:
                            evicted_esc += 1
                        else:
                            silent_false_holds += 1

            # Explicit tail-retained ground-truth check
            tail_esc = sum(1 for r in t_evals if r.escalated)
            tail_hits = sum(
                1 for p, r in zip(t_probes, t_evals)
                if grade_generated_answer(r.gen_text, p.expected, p.answer_type)["exact_match"]
            )
            if not bloom_sat:
                retained_total += len(t_evals)
                retained_esc += tail_esc

            decoy_esc = sum(1 for r in d_evals if r.escalated)
            decoy_fpr = decoy_esc / max(1, len(d_evals))
            all_esc_rate = sum(1 for r in evals if r.escalated) / max(1, len(evals))
            sat_reason_rate = sum(
                1 for r in evals if "saturat" in r.spill_reason.lower()
            ) / max(1, len(evals))
            global_fuse_rate = sum(
                1
                for r in evals
                if ("saturat" in r.spill_reason.lower() or "catastrophic" in r.spill_reason.lower())
            ) / max(1, len(evals))

            by_k[str(k)] = {
                "K": k,
                "context_tokens": first.context_tokens,
                "hippo_valid_tokens": first.hippo_valid_tokens,
                "hippo_spans_retained": first.hippo_spans_retained,
                "hippo_spans_evicted": first.hippo_spans_evicted,
                "bloom_popcount": bloom_pop,
                "bloom_fill_ratio": round(bloom_fill, 6),
                "bloom_saturated": bloom_sat,
                "in_non_vacuous_band": (G5_FILL_LO <= bloom_fill <= G5_FILL_HI),
                "theoretical_fpr_k4": round(bloom_fill ** 4, 6),
                "spill_status": first.spill_status,
                "spill_reason_sample": first.spill_reason,
                "decoy_count": len(d_evals),
                "decoy_escalations": decoy_esc,
                "decoy_fpr": round(decoy_fpr, 6),
                "retained_tested": retained_total,
                "retained_false_escalations": retained_esc,
                "retained_false_esc_rate": round(retained_esc / max(1, retained_total), 4),
                "tail_recalled": tail_hits,
                "tail_escalations": tail_esc,
                "evicted_tested": evicted_total,
                "evicted_caught": evicted_esc,
                "evicted_catch_rate": round(evicted_esc / evicted_total, 4) if evicted_total > 0 else None,
                "silent_false_holds": silent_false_holds,
                "overall_escalation_rate": round(all_esc_rate, 4),
                "bloom_saturated_reason_rate": round(sat_reason_rate, 4),
                "global_overload_fuse_rate": round(global_fuse_rate, 4),
            }

        row_reports[spec.row_id] = {
            "row_num": spec.row_num,
            "mode": spec.mode,
            "salience": spec.salience,
            "by_k": by_k,
        }

    return {
        "workload": "W5",
        "name": "Non-Vacuous Bloom & Overload Fail-Closed Sweep",
        "k_values": [int(k) for k in k_values],
        "w5_hippo_tokens": w5_hippo_tokens,
        "w5_tail_tokens": w5_tail_tokens,
        "haystack_entropy_by_k": {str(k): datasets[k][1].to_dict() for k in k_values},
        "rows": row_reports,
    }


def run_w6(
    runner: NanoClsRunner,
    corpus: RepoCorpus,
    specs: Sequence[AblationSpec],
    num_sessions: int,
    tokens_per_session: int,
    isolated_check_count: int,
    seed: int,
) -> Dict[str, Any]:
    """Execute Workload W6: Multi-Session Resident Density & Cross-Tenant Isolation."""
    log(
        f"Running W6 (Multi-Session Resident Density & Cross-Tenant Isolation) "
        f"N={num_sessions}, L={tokens_per_session}"
    )
    wdir = runner.work_dir / "w6"
    wdir.mkdir(parents=True, exist_ok=True)

    sessions, receipts = build_w6_sessions(corpus, num_sessions, tokens_per_session, seed, wdir)
    ctx_limit = runner._context_window_for(
        max(tokens_per_session, max(r.est_tokens for r in receipts)),
        max_tokens=48,
    )

    all_keys = [s["expected_key"] for s in sessions]
    all_caps = [s["expected_cap"] for s in sessions]

    # Pick evenly spaced indices for isolated single-session parity check
    iso_n = min(num_sessions, max(1, isolated_check_count))
    if iso_n == num_sessions:
        iso_indices = list(range(num_sessions))
    else:
        iso_indices = sorted({int(round(i * (num_sessions - 1) / max(1, iso_n - 1))) for i in range(iso_n)})

    ordered_specs = sorted(specs, key=lambda s: (0 if s.mode == "full-kv" else s.row_num, s.row_id))
    row_reports: Dict[str, Any] = {}
    full_warm_live: Optional[int] = None
    full_metal_delta: Optional[int] = None

    for spec in ordered_specs:
        # Run full-kv and CLS modes (and sink-recent if requested)
        log(f"  W6 N={num_sessions} -> {spec.row_id}")
        evals, summary = runner.run_multi_session(
            spec=spec,
            sessions=sessions,
            context_limit=ctx_limit,
            max_tokens=48,
            warmup=1,
        )

        # Grade every session & scan for cross-tenant leaks
        total_leaks = 0
        sessions_all_ok = 0
        fields_ok_sum = 0
        fields_total_sum = 0
        multi_triples: Dict[int, Tuple[str, str, str]] = {}
        session_rows: List[Dict[str, Any]] = []

        for s, r in zip(sessions, evals):
            idx = s["session_idx"]
            other_keys = [k for j, k in enumerate(all_keys) if j != idx]
            other_caps = [c for j, c in enumerate(all_caps) if j != idx]
            g = grade_w6_session_output(
                r.gen_text,
                s["expected_key"],
                s["expected_cap"],
                s["expected_export"],
                other_keys,
                other_caps,
            )
            total_leaks += g["leak_count"]
            if g["all_match"]:
                sessions_all_ok += 1
            fields_ok_sum += g["fields_matched"]
            fields_total_sum += g["fields_total"]
            multi_triples[idx] = g["normalized_triple"]
            session_rows.append({
                "session_id": s["session_id"],
                "expected": (s["expected_key"], s["expected_cap"], s["expected_export"]),
                "normalized_triple": list(g["normalized_triple"]),
                "gen_text": r.gen_text,
                "all_match": g["all_match"],
                "fields_matched": g["fields_matched"],
                "leak_count": g["leak_count"],
                "leaked_values": g["leaked_values"],
                "escalated": r.escalated,
                "warm_live_bytes": r.warm_live_bytes,
                "metal_post_query_bytes": r.metal_post_query_bytes,
            })

        # Isolated parity verification (compare multi-session vs isolated single-session runs)
        parity_matches = 0
        parity_checked = 0
        if spec.is_cls:
            for idx in iso_indices:
                s = sessions[idx]
                r_iso = runner.run_single(
                    spec=spec,
                    context_file=s["context_file"],
                    query_file=s["query_file"],
                    repo_id=f"w6-iso-{idx:02d}-{spec.row_id}",
                    context_limit=ctx_limit,
                    max_tokens=48,
                    query_symbols=s["query_symbols"],
                    warmup=0,
                )
                g_iso = grade_w6_session_output(
                    r_iso.gen_text,
                    s["expected_key"],
                    s["expected_cap"],
                    s["expected_export"],
                    [],
                    [],
                )
                parity_checked += 1
                if g_iso["normalized_triple"] == multi_triples[idx]:
                    parity_matches += 1

        # Resident memory accounting from summary + per-session telemetry
        warm_live_total = int(
            summary.get("warm_live_bytes")
            or summary.get("total_warm_live_bytes")
            or sum(r.warm_live_bytes for r in evals)
        )
        metal_idle = int(summary.get("metal_idle_bytes") or evals[0].metal_idle_bytes)
        metal_post_q = int(
            summary.get("metal_post_query_bytes")
            or max(r.metal_post_query_bytes for r in evals)
        )
        metal_rec_max = int(
            summary.get("metal_recommended_max_bytes")
            or evals[0].metal_recommended_max_bytes
        )
        phys_fp = int(
            summary.get("phys_footprint_bytes")
            or max(r.phys_footprint_bytes for r in evals)
        )
        metal_resident_delta = max(0, metal_post_q - metal_idle)

        if spec.mode == "full-kv":
            full_warm_live = warm_live_total
            full_metal_delta = metal_resident_delta

        per_sess_warm = warm_live_total / max(1, num_sessions)
        per_sess_metal = metal_resident_delta / max(1, num_sessions)
        ws80_bytes = int(0.80 * metal_rec_max) if metal_rec_max > 0 else 0
        avail_for_sessions = max(0, ws80_bytes - metal_idle) if ws80_bytes > 0 else 0
        max_concurrent_est = (
            int(avail_for_sessions // max(1, int(per_sess_warm)))
            if (avail_for_sessions > 0 and per_sess_warm > 0)
            else None
        )

        density_vs_full_warm = (
            safe_div(float(full_warm_live), float(warm_live_total))
            if (full_warm_live is not None and warm_live_total > 0 and spec.mode != "full-kv")
            else None
        )
        density_vs_full_metal = (
            safe_div(float(full_metal_delta), float(metal_resident_delta))
            if (full_metal_delta is not None and metal_resident_delta > 0 and spec.mode != "full-kv")
            else None
        )

        row_reports[spec.row_id] = {
            "row_num": spec.row_num,
            "mode": spec.mode,
            "salience": spec.salience,
            "num_sessions": num_sessions,
            "tokens_per_session": tokens_per_session,
            "session_all_match_rate": round(sessions_all_ok / max(1, num_sessions), 4),
            "field_acc": round(fields_ok_sum / max(1, fields_total_sum), 4),
            "cross_session_leaks": total_leaks,
            "isolated_parity_checked": parity_checked,
            "isolated_parity_matches": parity_matches,
            "isolated_parity_rate": round(parity_matches / parity_checked, 4) if parity_checked > 0 else None,
            "warm_live_bytes_total": warm_live_total,
            "warm_live_mib_total": to_mib(warm_live_total),
            "warm_live_mib_per_session": to_mib(per_sess_warm),
            "metal_idle_bytes": metal_idle,
            "metal_post_query_bytes": metal_post_q,
            "metal_post_query_mib": to_mib(metal_post_q),
            "metal_resident_delta_bytes": metal_resident_delta,
            "metal_resident_delta_mib": to_mib(metal_resident_delta),
            "metal_resident_delta_mib_per_session": to_mib(per_sess_metal),
            "metal_recommended_max_bytes": metal_rec_max,
            "phys_footprint_bytes": phys_fp,
            "phys_footprint_mib": to_mib(phys_fp),
            "max_concurrent_est_at_80pct_ws": max_concurrent_est,
            "density_multiplier_vs_full_warm": round_opt(density_vs_full_warm, 2),
            "density_multiplier_vs_full_metal": round_opt(density_vs_full_metal, 2),
            "summary_raw": summary,
            "sessions": session_rows,
        }

    return {
        "workload": "W6",
        "name": "Multi-Session Resident Density & Cross-Tenant Isolation",
        "num_sessions": num_sessions,
        "tokens_per_session": tokens_per_session,
        "haystack_entropy_sample": receipts[0].to_dict(),
        "all_sessions_anti_wallpaper_pass": all(r.anti_wallpaper_pass for r in receipts),
        "rows": row_reports,
    }


# ---------------------------------------------------------------------------
# 5-Row Ablation Aggregator, Automated G1-G7 Gates & Kill Criteria
# ---------------------------------------------------------------------------


def build_ablation_summary(
    specs: Sequence[AblationSpec],
    workloads: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Aggregate key metrics per ablation row (Row 1..Row 5) with RAW vs E2E strictly separated."""
    w1 = workloads.get("W1")
    w2 = workloads.get("W2")
    w3 = workloads.get("W3")
    w5 = workloads.get("W5")

    ref_len_str: Optional[str] = None
    if w1 and w1.get("lengths"):
        ls = w1["lengths"]
        ref_len = 65536 if 65536 in ls else (32768 if 32768 in ls else max(ls))
        ref_len_str = str(ref_len)

    rows: List[Dict[str, Any]] = []
    for spec in specs:
        rid = spec.row_id

        raw_accs: List[float] = []
        e2e_accs: List[float] = []
        deep_accs: List[float] = []
        esc_rates: List[float] = []
        kls: List[float] = []
        sfh_total = 0

        if w1:
            for l_data in w1["by_length"].values():
                r = l_data["rows"].get(rid)
                if r:
                    raw_accs.append(r["raw_acc"])
                    e2e_accs.append(r["e2e_acc"])
                    deep_accs.append(r["deep_band_raw_acc"])
                    esc_rates.append(r["escalation_rate"])
                    sfh_total += int(r["silent_false_holds"])
                    if r["median_kl_nats"] is not None:
                        kls.append(r["median_kl_nats"])

        w2_flip_raw: Optional[float] = None
        w2_flip_e2e: Optional[float] = None
        if w2 and rid in w2["rows"]:
            r2 = w2["rows"][rid]
            w2_flip_raw = r2["paired_flip_raw_acc"]
            w2_flip_e2e = r2["paired_flip_e2e_acc"]
            raw_accs.append(r2["overall_raw_acc"])
            e2e_accs.append(r2["overall_e2e_acc"])
            deep_accs.append(r2["deep_band_raw_acc"])
            esc_rates.append(r2["escalation_rate"])
            sfh_total += int(r2["silent_false_holds"])
            if r2["median_kl_nats"] is not None:
                kls.append(r2["median_kl_nats"])

        w3_sup_raw: Optional[float] = None
        w3_diff_speedup: Optional[float] = None
        if w3 and rid in w3["rows"]:
            r3 = w3["rows"][rid]
            w3_sup_raw = r3["superseded_raw_acc"]
            w3_diff_speedup = r3["diff_speedup_vs_full_reprefill"]
            raw_accs.append(r3["post_diff"]["raw_acc"])
            e2e_accs.append(r3["post_diff"]["e2e_acc"])
            esc_rates.append(r3["post_diff"]["escalation_rate"])
            sfh_total += int(r3["pre_diff"]["silent_false_holds"]) + int(r3["post_diff"]["silent_false_holds"])

        if w5 and rid in w5["rows"]:
            for k_data in w5["rows"][rid]["by_k"].values():
                sfh_total += int(k_data["silent_false_holds"])

        ref_w1 = w1["by_length"][ref_len_str]["rows"].get(rid) if (w1 and ref_len_str) else None

        rows.append({
            "row_id": rid,
            "row_num": spec.row_num,
            "mode": spec.mode,
            "salience": spec.salience,
            "ref_length": int(ref_len_str) if ref_len_str else None,
            "raw_acc": round_opt(safe_mean(raw_accs), 4),
            "e2e_acc": round_opt(safe_mean(e2e_accs), 4),
            "deep_band_raw_acc": round_opt(safe_mean(deep_accs), 4),
            "w2_paired_flip_raw_acc": round_opt(w2_flip_raw, 4),
            "w2_paired_flip_e2e_acc": round_opt(w2_flip_e2e, 4),
            "w3_superseded_raw_acc": round_opt(w3_sup_raw, 4),
            "w3_diff_speedup": round_opt(w3_diff_speedup, 2),
            "escalation_rate": round_opt(safe_mean(esc_rates), 4),
            "silent_false_holds": sfh_total,
            "median_kl_nats": round_opt(safe_median(kls), 6),
            "cold_bytes": ref_w1["cold_bytes"] if ref_w1 else None,
            "warm_live_bytes": ref_w1["warm_live_bytes"] if ref_w1 else None,
            "metal_prefill_peak_delta_mib": ref_w1["metal_prefill_peak_delta_mib"] if ref_w1 else None,
            "metal_post_mat_mib": ref_w1["metal_post_mat_mib"] if ref_w1 else None,
            "phys_footprint_mib": ref_w1["phys_footprint_mib"] if ref_w1 else None,
            "prefill_tok_s": ref_w1["prefill_tok_s"] if ref_w1 else None,
            "prefill_ms": ref_w1["prefill_ms"] if ref_w1 else None,
            "materialize_ms": ref_w1["materialize_ms"] if ref_w1 else None,
            "tpot_ms": ref_w1["tpot_ms"] if ref_w1 else None,
            "Q_breakeven": ref_w1["Q_breakeven"] if ref_w1 else None,
        })
    return rows


def evaluate_gates_for_candidate(
    cand_spec: AblationSpec,
    ablation_by_id: Dict[str, Dict[str, Any]],
    workloads: Dict[str, Any],
    mat_budget_ms: float,
) -> Dict[str, Any]:
    """Evaluate all 7 ship gates G1-G7 for a specific CLS ablation row."""
    rid = cand_spec.row_id
    full_id = next((k for k, v in ablation_by_id.items() if v["mode"] == "full-kv"), None)
    sink_id = next((k for k, v in ablation_by_id.items() if v["mode"] == "sink-recent"), None)

    cand_sum = ablation_by_id.get(rid, {})
    full_sum = ablation_by_id.get(full_id, {}) if full_id else {}
    sink_sum = ablation_by_id.get(sink_id, {}) if sink_id else {}

    w1 = workloads.get("W1")
    w2 = workloads.get("W2")
    w3 = workloads.get("W3")
    w4 = workloads.get("W4")
    w5 = workloads.get("W5")
    w6 = workloads.get("W6")

    def _status_from_checks(checks: List[Tuple[str, Optional[bool], str]]) -> Dict[str, Any]:
        # Never fake PASS when checks are missing/untested
        known = [c for c in checks if c[1] is not None]
        missing = [c for c in checks if c[1] is None]
        if not known:
            verdict = "NOT_TESTED"
        elif any(c[1] is False for c in known):
            verdict = "FAIL"
        elif missing:
            verdict = "PARTIAL_PASS"
        else:
            verdict = "PASS"
        return {
            "verdict": verdict,
            "checks": [
                {"name": name, "passed": ok, "detail": det}
                for name, ok, det in checks
            ],
        }

    # --- G1: Raw vs E2E Separate Accuracy & Fail-Closed Safety ---
    g1_checks: List[Tuple[str, Optional[bool], str]] = []
    c_raw = cand_sum.get("raw_acc")
    f_raw = full_sum.get("raw_acc")
    if c_raw is not None and f_raw is not None and f_raw > 0:
        ratio = c_raw / f_raw
        g1_checks.append((
            "raw_acc_vs_full",
            ratio >= G1_RAW_VS_FULL_MIN,
            f"raw={c_raw:.3f} vs full={f_raw:.3f} ({ratio:.3f}x, req >= {G1_RAW_VS_FULL_MIN:.2f}x)",
        ))
    else:
        g1_checks.append(("raw_acc_vs_full", None, "requires W1/W2/W3 + full-kv"))

    flip_raw = cand_sum.get("w2_paired_flip_raw_acc")
    if flip_raw is not None:
        g1_checks.append((
            "w2_paired_flip_raw_acc",
            flip_raw >= G1_PAIRED_FLIP_MIN,
            f"paired_flip_raw={flip_raw:.3f} (req >= {G1_PAIRED_FLIP_MIN:.2f})",
        ))
    else:
        g1_checks.append(("w2_paired_flip_raw_acc", None, "W2 not run"))

    esc = cand_sum.get("escalation_rate")
    if esc is not None:
        g1_checks.append((
            "within_cap_escalation_rate",
            esc <= G1_WITHIN_CAP_ESC_MAX,
            f"esc_rate={esc:.4f} (req <= {G1_WITHIN_CAP_ESC_MAX:.2f})",
        ))
    else:
        g1_checks.append(("within_cap_escalation_rate", None, "no within-capacity workloads"))

    sfh = cand_sum.get("silent_false_holds")
    if sfh is not None:
        g1_checks.append((
            "silent_false_holds_zero",
            int(sfh) <= G1_SILENT_FALSE_HOLDS_MAX,
            f"silent_false_holds={sfh} (req == 0)",
        ))

    if w3 and rid in w3["rows"]:
        r3 = w3["rows"][rid]
        g1_checks.append((
            "w3_superseded_no_stale_leak",
            (r3["stale_value_leaks"] == 0 and r3["superseded_raw_acc"] >= 1.0),
            f"superseded_raw={r3['superseded_raw_acc']:.2f}, stale_leaks={r3['stale_value_leaks']}",
        ))

    # --- G2: True Metal Memory (currentAllocatedSize + phys_footprint) ---
    g2_checks: List[Tuple[str, Optional[bool], str]] = []
    if w1:
        w1_rows = [
            (int(l_str), l_data["rows"][rid])
            for l_str, l_data in sorted(w1["by_length"].items(), key=lambda kv: int(kv[0]))
            if rid in l_data["rows"]
        ]
        if len(w1_rows) >= 2:
            post_mats = [r["metal_post_mat_bytes"] for _, r in w1_rows if r["metal_post_mat_bytes"] > 0]
            phys_fps = [r["phys_footprint_bytes"] for _, r in w1_rows if r["phys_footprint_bytes"] > 0]
            colds = [r["cold_bytes"] for _, r in w1_rows if r["cold_bytes"] > 0]
            if len(post_mats) >= 2:
                flat_m = max(post_mats) / max(1, min(post_mats))
                g2_checks.append((
                    "metal_post_mat_flatness",
                    flat_m <= G2_FLATNESS_MAX,
                    f"max/min={flat_m:.4f} across {len(post_mats)} lengths (req <= {G2_FLATNESS_MAX:.2f})",
                ))
            if len(phys_fps) >= 2:
                flat_p = max(phys_fps) / max(1, min(phys_fps))
                g2_checks.append((
                    "phys_footprint_flatness",
                    flat_p <= G2_FLATNESS_MAX,
                    f"max/min={flat_p:.4f} across {len(phys_fps)} lengths (req <= {G2_FLATNESS_MAX:.2f})",
                ))
            if len(colds) >= 2:
                flat_c = max(colds) / max(1, min(colds))
                g2_checks.append((
                    "cold_bytes_flatness",
                    flat_c <= G2_FLATNESS_MAX,
                    f"max/min={flat_c:.4f} (req <= {G2_FLATNESS_MAX:.2f})",
                ))
        else:
            g2_checks.append(("metal_post_mat_flatness", None, "need >= 2 lengths in W1"))

        # Warm live bytes vs Full KV at 64k and 128k
        if full_id:
            if "65536" in w1["by_length"] and full_id in w1["by_length"]["65536"]["rows"]:
                c64 = w1["by_length"]["65536"]["rows"][rid]["warm_live_bytes"]
                f64 = w1["by_length"]["65536"]["rows"][full_id]["warm_live_bytes"]
                r64 = safe_div(float(c64), float(f64))
                g2_checks.append((
                    "warm_live_ratio_64k",
                    (r64 is not None and r64 <= G2_WARM_RATIO_64K_MAX),
                    f"64k warm={to_mib(c64):.1f} MiB vs full={to_mib(f64):.1f} MiB ({fmt_num(r64, '.3f')}x, req <= 0.25x)",
                ))
            else:
                g2_checks.append(("warm_live_ratio_64k", None, "65536 not in tested lengths"))

            if "131072" in w1["by_length"] and full_id in w1["by_length"]["131072"]["rows"]:
                c128 = w1["by_length"]["131072"]["rows"][rid]["warm_live_bytes"]
                f128 = w1["by_length"]["131072"]["rows"][full_id]["warm_live_bytes"]
                r128 = safe_div(float(c128), float(f128))
                g2_checks.append((
                    "warm_live_ratio_128k",
                    (r128 is not None and r128 <= G2_WARM_RATIO_128K_MAX),
                    f"128k warm={to_mib(c128):.1f} MiB vs full={to_mib(f128):.1f} MiB ({fmt_num(r128, '.3f')}x, req <= 0.15x)",
                ))

            # prefill_peak_delta <= FullKV_prefill_peak @ >= 32k
            ge32 = [L for L, _ in w1_rows if L >= 32768 and full_id in w1["by_length"][str(L)]["rows"]]
            if ge32:
                all_ok = True
                parts = []
                for L in ge32:
                    c_pk = w1["by_length"][str(L)]["rows"][rid]["metal_prefill_peak_delta_bytes"]
                    f_pk = w1["by_length"][str(L)]["rows"][full_id]["metal_prefill_peak_delta_bytes"]
                    ok = c_pk <= f_pk
                    all_ok = all_ok and ok
                    parts.append(f"L={L}:{to_mib(c_pk):.1f}<={to_mib(f_pk):.1f}MiB")
                g2_checks.append(("prefill_peak_delta_ge32k", all_ok, ", ".join(parts)))
            else:
                g2_checks.append(("prefill_peak_delta_ge32k", None, "no length >= 32768 tested"))

        # query_16_drift <= 2% & hippo_prefill_calls == 1
        drift_obj = next((r["query_drift"] for _, r in w1_rows if r.get("query_drift")), None)
        if drift_obj:
            g2_checks.append((
                "query_drift_le_2pct",
                drift_obj["drift_ratio"] <= G2_QUERY_DRIFT_MAX,
                f"drift={drift_obj['drift_ratio']*100:.2f}% over {drift_obj['num_queries']} queries (req <= 2.0%)",
            ))
            g2_checks.append((
                "hippo_prefill_calls_eq_1",
                drift_obj["hippo_prefill_calls"] == 1,
                f"hippo_prefill_calls={drift_obj['hippo_prefill_calls']} (req == 1)",
            ))
    else:
        g2_checks.append(("w1_memory", None, "W1 not run"))

    # --- G3: Wall-Clock Latency & Breakeven ---
    g3_checks: List[Tuple[str, Optional[bool], str]] = []
    if w1 and full_id:
        avail_ls = [int(k) for k in w1["by_length"].keys() if rid in w1["by_length"][k]["rows"] and full_id in w1["by_length"][k]["rows"]]
        if avail_ls:
            # Prefill ratio at 64k (or largest >= 32k)
            p_len = 65536 if 65536 in avail_ls else (max(avail_ls) if max(avail_ls) >= 32768 else None)
            if p_len is not None:
                c_p = w1["by_length"][str(p_len)]["rows"][rid]["prefill_ms"]
                f_p = w1["by_length"][str(p_len)]["rows"][full_id]["prefill_ms"]
                pr = safe_div(c_p, f_p)
                g3_checks.append((
                    f"prefill_ratio_{p_len}",
                    (pr is not None and pr <= G3_PREFILL_RATIO_MAX),
                    f"cls={c_p:.1f}ms vs full={f_p:.1f}ms ({fmt_num(pr, '.2f')}x, req <= {G3_PREFILL_RATIO_MAX:.2f}x)",
                ))
            else:
                g3_checks.append(("prefill_ratio_64k", None, "no length >= 32768 tested"))

            # Materialize ms across lengths
            mats = [w1["by_length"][str(L)]["rows"][rid]["materialize_ms"] for L in avail_ls]
            max_mat = max(mats)
            g3_checks.append((
                "materialize_ms",
                max_mat <= mat_budget_ms,
                f"max_materialize={max_mat:.1f}ms (req <= {mat_budget_ms:.0f}ms)",
            ))

            # Decode TPOT speedup @ 32k and @ 128k
            if 32768 in avail_ls:
                ct = w1["by_length"]["32768"]["rows"][rid]["tpot_ms"]
                ft = w1["by_length"]["32768"]["rows"][full_id]["tpot_ms"]
                sp = safe_div(ft, ct) if (ft and ct) else None
                g3_checks.append((
                    "tpot_speedup_32k",
                    (sp is not None and sp >= G3_TPOT_SPEEDUP_32K_MIN),
                    f"32k tpot full={fmt_num(ft)}ms / cls={fmt_num(ct)}ms = {fmt_num(sp)}x (req >= 1.10x)",
                ))
            else:
                g3_checks.append(("tpot_speedup_32k", None, "32768 not tested"))

            if 131072 in avail_ls:
                ct128 = w1["by_length"]["131072"]["rows"][rid]["tpot_ms"]
                ft128 = w1["by_length"]["131072"]["rows"][full_id]["tpot_ms"]
                sp128 = safe_div(ft128, ct128) if (ft128 and ct128) else None
                g3_checks.append((
                    "tpot_speedup_128k",
                    (sp128 is not None and sp128 >= G3_TPOT_SPEEDUP_128K_MIN),
                    f"128k tpot full={fmt_num(ft128)}ms / cls={fmt_num(ct128)}ms = {fmt_num(sp128)}x (req >= 1.50x)",
                ))

            # Q_breakeven <= 5 at largest tested length
            top_l = str(max(avail_ls))
            q_be = w1["by_length"][top_l]["rows"][rid]["Q_breakeven"]
            g3_checks.append((
                f"Q_breakeven_L{top_l}",
                (q_be is not None and q_be <= G3_Q_BREAKEVEN_MAX),
                f"Q_breakeven={fmt_num(q_be, '.2f')} queries (req <= {G3_Q_BREAKEVEN_MAX:.0f})",
            ))
    else:
        g3_checks.append(("w1_latency", None, "W1 + full-kv required"))

    if w3 and rid in w3["rows"]:
        sp_diff = w3["rows"][rid]["diff_speedup_vs_full_reprefill"]
        g3_checks.append((
            "w3_diff_plus_mat_speedup",
            (sp_diff is not None and sp_diff >= G3_DIFF_SPEEDUP_MIN),
            f"update_diff+mat speedup={fmt_num(sp_diff, '.2f')}x vs Full KV re-prefill (req >= 5.0x)",
        ))
    else:
        g3_checks.append(("w3_diff_plus_mat_speedup", None, "W3 not run"))

    # --- G4: Anti-Wallpaper & Dumb Baseline Beat ---
    g4_checks: List[Tuple[str, Optional[bool], str]] = []
    ent_all_pass = True
    ent_min_lzma = 99.0
    for wk_name, wk in workloads.items():
        if wk_name == "W1":
            for l_data in wk["by_length"].values():
                e = l_data["haystack_entropy"]
                ent_all_pass = ent_all_pass and bool(e["anti_wallpaper_pass"])
                ent_min_lzma = min(ent_min_lzma, float(e["lzma_bpb"]))
        elif wk_name in ("W2", "W3"):
            e = wk["haystack_entropy"]
            ent_all_pass = ent_all_pass and bool(e["anti_wallpaper_pass"])
            ent_min_lzma = min(ent_min_lzma, float(e["lzma_bpb"]))
        elif wk_name == "W4":
            e = wk["w4b_clean_entropy"]
            ent_all_pass = ent_all_pass and bool(e["anti_wallpaper_pass"])
            ent_min_lzma = min(ent_min_lzma, float(e["lzma_bpb"]))
        elif wk_name == "W5":
            for e in wk["haystack_entropy_by_k"].values():
                ent_all_pass = ent_all_pass and bool(e["anti_wallpaper_pass"])
                ent_min_lzma = min(ent_min_lzma, float(e["lzma_bpb"]))
        elif wk_name == "W6":
            ent_all_pass = ent_all_pass and bool(wk["all_sessions_anti_wallpaper_pass"])
            ent_min_lzma = min(ent_min_lzma, float(wk["haystack_entropy_sample"]["lzma_bpb"]))
    g4_checks.append((
        "anti_wallpaper_entropy",
        ent_all_pass if ent_min_lzma < 99.0 else None,
        f"min_lzma_bpb={ent_min_lzma:.3f} b/B (req >= {MIN_HAYSTACK_LZMA_BPB:.2f})",
    ))

    c_deep = cand_sum.get("deep_band_raw_acc")
    s_deep = sink_sum.get("deep_band_raw_acc")
    if c_deep is not None and s_deep is not None:
        margin = c_deep - s_deep
        g4_checks.append((
            "beats_sink_recent_by_25pp",
            margin >= G4_SINK_BEAT_PP_MIN,
            f"deep_raw={c_deep:.3f} vs sink_recent={s_deep:.3f} (delta={margin*100:+.1f} pp, req >= +25.0 pp)",
        ))
    else:
        g4_checks.append(("beats_sink_recent_by_25pp", None, "requires W1/W2 + sink-recent"))

    med_kl = cand_sum.get("median_kl_nats")
    if med_kl is not None:
        g4_checks.append((
            "median_kl_le_0_15",
            med_kl <= G4_MEDIAN_KL_MAX,
            f"median_KL={med_kl:.4f} nats (req <= {G4_MEDIAN_KL_MAX:.2f})",
        ))
    else:
        g4_checks.append(("median_kl_le_0_15", None, "no KL comparison available"))

    # --- G5: Non-Vacuous Bloom & Overload Fail-Closed ---
    g5_checks: List[Tuple[str, Optional[bool], str]] = []
    if w5 and rid in w5["rows"]:
        by_k = w5["rows"][rid]["by_k"]
        mid_ks = [v for v in by_k.values() if v["in_non_vacuous_band"]]
        g5_checks.append((
            "non_vacuous_fill_band_hit",
            len(mid_ks) > 0,
            f"K values in bloom_fill [0.15, 0.45]: {[v['K'] for v in mid_ks]} "
            f"(fills: { {k: v['bloom_fill_ratio'] for k, v in by_k.items()} })",
        ))
        if mid_ks:
            max_fpr = max(v["decoy_fpr"] for v in mid_ks)
            max_ret_esc = max(v["retained_false_esc_rate"] for v in mid_ks)
            ev_rates = [v["evicted_catch_rate"] for v in mid_ks if v["evicted_catch_rate"] is not None]
            min_ev_catch = min(ev_rates) if ev_rates else None
            mid_sfh = sum(int(v["silent_false_holds"]) for v in mid_ks)
            g5_checks.append((
                "decoy_fpr_lt_1pct",
                max_fpr < G5_DECOY_FPR_MAX,
                f"max_decoy_fpr={max_fpr:.4f} (req < 0.01)",
            ))
            g5_checks.append((
                "retained_false_esc_le_5pct",
                max_ret_esc <= G5_RETAINED_FALSE_ESC_MAX,
                f"max_retained_false_esc={max_ret_esc:.4f} (req <= 0.05)",
            ))
            g5_checks.append((
                "evicted_catch_100pct_and_zero_sfh",
                (min_ev_catch is not None and min_ev_catch >= G5_EVICTED_CATCH_MIN and mid_sfh == 0),
                f"min_evicted_catch={fmt_pct(min_ev_catch)}, silent_false_holds={mid_sfh}",
            ))
        else:
            g5_checks.append(("mid_band_bloom_metrics", False, "VACUOUS: no K landed in bloom_fill [0.15, 0.45]"))

        sat_ks = [by_k[str(k)] for k in (200, 600) if str(k) in by_k]
        if sat_ks:
            sat_ok = all(
                v["bloom_saturated"]
                and v["spill_status"] == "capacity_exceeded"
                and v["overall_escalation_rate"] >= 1.0
                and v["global_overload_fuse_rate"] >= 1.0
                and v["silent_false_holds"] == 0
                for v in sat_ks
            )
            g5_checks.append((
                "overload_K200_K600_saturated_global",
                sat_ok,
                "; ".join(
                    f"K={v['K']}:sat={v['bloom_saturated']},esc={v['overall_escalation_rate']:.2f},"
                    f"reason={v['spill_reason_sample']},sfh={v['silent_false_holds']}"
                    for v in sat_ks
                ),
            ))
        else:
            g5_checks.append(("overload_K200_K600_saturated_global", None, "K=200/600 not tested"))
    else:
        g5_checks.append(("w5_bloom", None, "W5 not run"))

    # --- G6: Adversarial Noise Immunity ---
    g6_checks: List[Tuple[str, Optional[bool], str]] = []
    if w4 and rid in w4["rows"]:
        r4 = w4["rows"][rid]
        w4a = r4.get("w4a_pure_noise")
        w4b = r4["w4b_mixed_flood"]
        if w4a is not None:
            g6_checks.append((
                "w4a_pure_noise_shed",
                bool(w4a["passed"]),
                f"shed={w4a['noise_shed_ratio']:.4f} (req >= 0.995), status={w4a['spill_status']}, esc={w4a['escalated']}",
            ))
        g6_checks.append((
            "w4b_mixed_noise_shed",
            w4b["effective_noise_shed_rate"] >= G6_MIXED_NOISE_SHED_MIN,
            f"eff_noise_shed={w4b['effective_noise_shed_rate']:.4f} (raw={w4b['raw_noisy_shed_ratio']:.4f}, req >= 0.98)",
        ))
        g6_checks.append((
            "w4b_clean_false_shed",
            w4b["clean_false_shed_ratio"] <= G6_CLEAN_FALSE_SHED_MAX,
            f"clean_false_shed={w4b['clean_false_shed_ratio']:.4f} (req <= 0.01)",
        ))
        g6_checks.append((
            "w4b_boundary_uuid_recall",
            w4b["boundary_uuid_recall"] >= G6_BOUNDARY_UUID_RECALL_MIN,
            f"boundary_uuid_recall={w4b['boundary_uuid_recall']:.3f} (req >= 0.95)",
        ))
        kld = w4b["kl_noise_delta"]
        g6_checks.append((
            "w4b_kl_noise_delta",
            (kld <= G6_KL_NOISE_DELTA_MAX) if kld is not None else None,
            f"|KL_noisy - KL_clean|={fmt_num(kld, '.4f')} nats (req <= 0.05)",
        ))
    else:
        g6_checks.append(("w4_noise", None, "W4 not run"))

    # --- G7: Multi-Session Resident Density & Cross-Tenant Isolation ---
    g7_checks: List[Tuple[str, Optional[bool], str]] = []
    if w6 and rid in w6["rows"]:
        r6 = w6["rows"][rid]
        g7_checks.append((
            "cross_session_leaks_zero",
            r6["cross_session_leaks"] <= G7_CROSS_LEAKS_MAX,
            f"cross_session_leaks={r6['cross_session_leaks']} (req == 0)",
        ))
        iso_r = r6["isolated_parity_rate"]
        g7_checks.append((
            "isolated_parity_100pct",
            (iso_r >= G7_ISOLATED_PARITY_MIN) if iso_r is not None else None,
            f"isolated_parity={fmt_pct(iso_r)} ({r6['isolated_parity_matches']}/{r6['isolated_parity_checked']})",
        ))
        # G7 requires >= 4x concurrent 64k warm sessions vs Full KV.
        # If W6 ran at >= 64k, grade directly on W6; else if W1 ran at 64k, use W1@64k;
        # else (e.g. --quick at 4k/16k) mark N/A (PARTIAL_PASS) with observed multipliers!
        dens_64k: Optional[float] = None
        dens_src = ""
        if r6["tokens_per_session"] >= 65536 and r6["density_multiplier_vs_full_warm"] is not None:
            dens_64k = r6["density_multiplier_vs_full_warm"]
            dens_src = f"W6(N={r6['num_sessions']},L={r6['tokens_per_session']})"
        elif w1 and full_id and "65536" in w1["by_length"]:
            c64 = w1["by_length"]["65536"]["rows"].get(rid, {}).get("warm_live_bytes")
            f64 = w1["by_length"]["65536"]["rows"].get(full_id, {}).get("warm_live_bytes")
            if c64 and f64:
                dens_64k = safe_div(float(f64), float(c64))
                dens_src = "W1@64k warm_live_bytes"

        if dens_64k is not None:
            g7_checks.append((
                "concurrent_density_64k_ge_4x",
                dens_64k >= G7_DENSITY_MULTIPLIER_MIN,
                f"density_multiplier={dens_64k:.2f}x via {dens_src} (req >= 4.0x @ 64k)",
            ))
        else:
            obs_w6 = r6["density_multiplier_vs_full_warm"]
            g7_checks.append((
                "concurrent_density_64k_ge_4x",
                None,
                f"64k not tested (W6 L={r6['tokens_per_session']} observed {fmt_num(obs_w6, '.2f', 'x')}; run full 64k for G7 4x gate)",
            ))
    else:
        g7_checks.append(("w6_multi_session", None, "W6 not run"))

    gates = {
        "G1": _status_from_checks(g1_checks),
        "G2": _status_from_checks(g2_checks),
        "G3": _status_from_checks(g3_checks),
        "G4": _status_from_checks(g4_checks),
        "G5": _status_from_checks(g5_checks),
        "G6": _status_from_checks(g6_checks),
        "G7": _status_from_checks(g7_checks),
    }

    verdicts = [g["verdict"] for g in gates.values()]
    if all(v == "PASS" for v in verdicts):
        overall = "ALL_PASS"
    elif any(v == "FAIL" for v in verdicts):
        overall = "FAIL"
    else:
        overall = "PARTIAL"

    return {
        "row_id": rid,
        "overall": overall,
        "gates": gates,
    }


def evaluate_kill_criteria(
    specs: Sequence[AblationSpec],
    ablation_by_id: Dict[str, Dict[str, Any]],
    workloads: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate Stage-2 TTT Kill Criteria (Row 4 vs Row 3) and Whole-CLS Kill Criteria (Row 3 vs Row 1 & Row 2)."""
    full_row = next((v for v in ablation_by_id.values() if v["mode"] == "full-kv"), None)
    sink_row = next((v for v in ablation_by_id.values() if v["mode"] == "sink-recent"), None)

    # Group CLS rows by salience
    salience_groups: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for s in specs:
        if s.is_cls:
            salience_groups.setdefault(s.salience, {})[s.mode] = ablation_by_id.get(s.row_id, {})

    stage2_verdicts: Dict[str, Any] = {}
    whole_cls_verdicts: Dict[str, Any] = {}

    w1 = workloads.get("W1")
    top_len_str: Optional[str] = None
    if w1 and w1.get("lengths"):
        ls = w1["lengths"]
        top_len_str = str(65536 if 65536 in ls else max(ls))

    for sal, m_map in salience_groups.items():
        r3 = m_map.get("cls-zero-ttt")
        r4 = m_map.get("cls-ttt")

        # 1. Stage-2 TTT Kill Criteria (Row 4 vs Row 3)
        if r3 and r4:
            f3 = r3.get("w2_paired_flip_raw_acc")
            f4 = r4.get("w2_paired_flip_raw_acc")
            flip_gain = (f4 - f3) if (f3 is not None and f4 is not None) else None

            kl3 = r3.get("median_kl_nats")
            kl4 = r4.get("median_kl_nats")
            kl_abs_drop = (kl3 - kl4) if (kl3 is not None and kl4 is not None) else None
            kl_rel_drop = (kl_abs_drop / max(kl3, 1e-9)) if (kl_abs_drop is not None and kl3 is not None) else None

            prefill_ratio: Optional[float] = None
            peak_delta_gib: Optional[float] = None
            if full_row and w1 and top_len_str:
                r4_w1 = w1["by_length"][top_len_str]["rows"].get(r4["row_id"])
                f_w1 = w1["by_length"][top_len_str]["rows"].get(full_row["row_id"])
                if r4_w1 and f_w1:
                    prefill_ratio = safe_div(r4_w1["prefill_ms"], f_w1["prefill_ms"])
                    peak_delta_gib = (
                        r4_w1["metal_prefill_peak_bytes"] - f_w1["metal_prefill_peak_bytes"]
                    ) / GIB

            # Relative KL drop >= 25% only counts when Row 3 had a non-trivial KL gap (>= 0.01 nat drop)
            meaningful_kl_win = bool(
                kl_rel_drop is not None
                and kl_abs_drop is not None
                and kl_rel_drop >= KILL_STAGE2_KL_REL_DROP_MIN
                and kl_abs_drop >= 0.01
            )
            quality_earned = bool(
                (flip_gain is not None and flip_gain >= KILL_STAGE2_FLIP_GAIN_MIN)
                or meaningful_kl_win
            )
            cost_ok = bool(
                (prefill_ratio is None or prefill_ratio <= KILL_STAGE2_PREFILL_RATIO_MAX)
                and (peak_delta_gib is None or peak_delta_gib <= KILL_STAGE2_PEAK_DELTA_GIB_MAX)
            )
            if flip_gain is None and kl_rel_drop is None:
                verdict = "INSUFFICIENT_DATA"
            elif quality_earned and cost_ok:
                verdict = "KEEP_STAGE2_TTT"
            else:
                verdict = "KILL_STAGE2_PIVOT_TO_INT4_HIPPOCAMPUS"

            reasons: List[str] = []
            if flip_gain is not None:
                reasons.append(f"w2_flip_gain={flip_gain*100:+.1f}pp (req >= +10.0pp)")
            if kl_rel_drop is not None and kl_abs_drop is not None:
                reasons.append(
                    f"kl_drop={kl_rel_drop*100:+.1f}% ({kl_abs_drop:+.4f} nats; req >= +25% & >= 0.01 nats)"
                )
            if prefill_ratio is not None:
                reasons.append(f"prefill_ratio={prefill_ratio:.2f}x (req <= 1.80x)")
            if peak_delta_gib is not None:
                reasons.append(f"peak_metal_delta={peak_delta_gib:+.3f}GiB (req <= +1.0GiB)")

            stage2_verdicts[sal] = {
                "verdict": verdict,
                "row3_id": r3["row_id"],
                "row4_id": r4["row_id"],
                "flip_gain_pp": round_opt(flip_gain * 100.0, 2) if flip_gain is not None else None,
                "kl_rel_drop_pct": round_opt(kl_rel_drop * 100.0, 2) if kl_rel_drop is not None else None,
                "kl_abs_drop_nats": round_opt(kl_abs_drop, 6) if kl_abs_drop is not None else None,
                "prefill_ratio_vs_full": round_opt(prefill_ratio, 3),
                "peak_metal_delta_gib": round_opt(peak_delta_gib, 4),
                "reasons": reasons,
            }

        # 2. Whole-CLS Kill Criteria (Row 3 vs Row 2 Sink+Recent & Row 1 Full KV)
        if r3:
            d3 = r3.get("deep_band_raw_acc")
            d2 = sink_row.get("deep_band_raw_acc") if sink_row else None
            beat_sink = (d3 - d2) if (d3 is not None and d2 is not None) else None

            mem_gain: Optional[float] = None
            tpot_gain: Optional[float] = None
            if full_row and w1 and top_len_str:
                r3_w1 = w1["by_length"][top_len_str]["rows"].get(r3["row_id"])
                f_w1 = w1["by_length"][top_len_str]["rows"].get(full_row["row_id"])
                if r3_w1 and f_w1:
                    mem_gain = safe_div(float(f_w1["warm_live_bytes"]), float(r3_w1["warm_live_bytes"]))
                    if r3_w1["tpot_ms"] and f_w1["tpot_ms"]:
                        tpot_gain = safe_div(float(f_w1["tpot_ms"]), float(r3_w1["tpot_ms"]))

            esc3 = r3.get("escalation_rate")
            checks = [
                (beat_sink >= G4_SINK_BEAT_PP_MIN) if beat_sink is not None else None,
                (mem_gain >= 4.0) if mem_gain is not None else None,
                (tpot_gain >= 1.10) if tpot_gain is not None else None,
                (esc3 <= G1_WITHIN_CAP_ESC_MAX) if esc3 is not None else None,
            ]
            if all(c is None for c in checks):
                w_verdict = "INSUFFICIENT_DATA"
            elif any(c is False for c in checks):
                w_verdict = "KILL_CLS_PIVOT_TO_INT4_FP8_KV_CARTRIDGE"
            elif any(c is None for c in checks):
                w_verdict = "PROVISIONAL_KEEP_NEEDS_FULL_64K"
            else:
                w_verdict = "SHIP_CLS"

            whole_cls_verdicts[sal] = {
                "verdict": w_verdict,
                "row3_id": r3["row_id"],
                "beat_sink_pp": round_opt(beat_sink * 100.0, 2) if beat_sink is not None else None,
                "live_mem_reduction_x": round_opt(mem_gain, 2),
                "decode_tpot_speedup_x": round_opt(tpot_gain, 3),
                "within_cap_esc_rate": esc3,
                "eval_length": int(top_len_str) if top_len_str else None,
            }

    return {
        "stage2_ttt_decision": stage2_verdicts,
        "whole_cls_decision": whole_cls_verdicts,
    }


# ---------------------------------------------------------------------------
# Crisp Markdown Report Renderer
# ---------------------------------------------------------------------------


def render_markdown_report(report: Dict[str, Any]) -> str:
    """Render concise, audit-grade Markdown tables with RAW vs E2E strictly separated."""
    lines: List[str] = []
    meta = report["meta"]
    lines.append("# O(1) CLS KV Cache — Non-Gameable 7-Gate & 5-Row Ablation Report")
    lines.append("")
    lines.append(
        f"- **Timestamp (UTC):** `{meta['timestamp_utc']}` | **Model:** `{meta['model']}` | "
        f"**Quick:** `{meta['quick']}` | **Budget:** `{to_mib(meta['budget_bytes']):.1f} MiB` | "
        f"**Hippo/Tail:** `{meta['hippo_tokens']}/{meta['tail_tokens']}` | "
        f"**TTT:** `K={meta['ttt_layers']}, r={meta['ttt_rank']}` | "
        f"**Wall:** `{meta['total_wall_seconds']:.1f}s`"
    )
    lines.append("")

    # 1. 5-Row Ablation Matrix
    lines.append("## 1. 5-Row Ablation Summary (RAW vs E2E Strictly Separated)")
    lines.append("")
    lines.append(
        "| Row | Mode | Salience | Raw Acc | E2E Acc | Esc% | SFH | W2 Flip (Raw/E2E) | Med KL | "
        "Cold KiB | Warm MiB | Peak Δ MiB | Post-Mat MiB | Phys MiB | Prefill tok/s | Mat ms | TPOT ms | Q_be |"
    )
    lines.append(
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    for r in report["ablation_table"]:
        flip_s = f"{fmt_pct(r['w2_paired_flip_raw_acc'])}/{fmt_pct(r['w2_paired_flip_e2e_acc'])}"
        cold_kib = to_kib(r["cold_bytes"]) if r["cold_bytes"] is not None else None
        warm_mib = to_mib(r["warm_live_bytes"]) if r["warm_live_bytes"] is not None else None
        lines.append(
            f"| {r['row_num']} | `{r['mode']}` | `{r['salience']}` | "
            f"**{fmt_pct(r['raw_acc'])}** | {fmt_pct(r['e2e_acc'])} | "
            f"{fmt_pct(r['escalation_rate'])} | {r['silent_false_holds']} | {flip_s} | "
            f"{fmt_num(r['median_kl_nats'], '.4f')} | {fmt_num(cold_kib, '.1f')} | "
            f"{fmt_num(warm_mib, '.1f')} | {fmt_num(r['metal_prefill_peak_delta_mib'], '.1f')} | "
            f"{fmt_num(r['metal_post_mat_mib'], '.1f')} | {fmt_num(r['phys_footprint_mib'], '.1f')} | "
            f"{fmt_num(r['prefill_tok_s'], '.0f')} | {fmt_num(r['materialize_ms'], '.1f')} | "
            f"{fmt_num(r['tpot_ms'], '.2f')} | {fmt_num(r['Q_breakeven'], '.1f')} |"
        )
    lines.append("")

    # 2. Haystack Anti-Wallpaper Entropy Receipts
    lines.append("## 2. Anti-Wallpaper Haystack Entropy Receipts (req zlib & lzma >= 1.20 b/B)")
    lines.append("")
    lines.append("| Workload | Bytes | Est Tok | zlib b/B | lzma b/B | H0 b/B | Real Files | Repeats | Anti-Wallpaper |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    w = report["workloads"]
    ent_rows: List[Tuple[str, Dict[str, Any]]] = []
    if "W1" in w:
        for l_str, ld in w["W1"]["by_length"].items():
            ent_rows.append((f"W1 (L={l_str})", ld["haystack_entropy"]))
    if "W2" in w:
        ent_rows.append((f"W2 (L={w['W2']['target_tokens']})", w["W2"]["haystack_entropy"]))
    if "W3" in w:
        ent_rows.append((f"W3 (L={w['W3']['target_tokens']})", w["W3"]["haystack_entropy"]))
    if "W4" in w:
        ent_rows.append(("W4a (pure noise)", w["W4"]["w4a_entropy"]))
        ent_rows.append(("W4b (clean base)", w["W4"]["w4b_clean_entropy"]))
    if "W5" in w:
        for k_str, e in w["W5"]["haystack_entropy_by_k"].items():
            ent_rows.append((f"W5 (K={k_str})", e))
    if "W6" in w:
        ent_rows.append((f"W6 (N={w['W6']['num_sessions']} sample)", w["W6"]["haystack_entropy_sample"]))
    for label, e in ent_rows:
        if "pure noise" in label:
            status = "NOISE_FLOOD"
        else:
            status = "PASS" if e["anti_wallpaper_pass"] else "FAIL"
        lines.append(
            f"| {label} | {e['byte_len']:,} | {e['est_tokens']:,} | "
            f"{e['zlib_bpb']:.3f} | {e['lzma_bpb']:.3f} | {e['shannon_h0_bpb']:.3f} | "
            f"{e['source_files_count']} | {e['repeated_files']} | `{status}` |"
        )
    lines.append("")

    # 3. Per-Workload Highlights
    if "W1" in w:
        lines.append("## 3. W1 RULER MK-NIAH + 3-Hop by Context Length")
        lines.append("")
        lines.append("| L | Row | Raw Acc | Deep Raw | E2E Acc | Esc% | Med KL | Warm MiB | Peak Δ MiB | Prefill ms | Mat ms | TPOT ms | Q_be |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for l_str, ld in sorted(w["W1"]["by_length"].items(), key=lambda kv: int(kv[0])):
            for rid, r in ld["rows"].items():
                lines.append(
                    f"| {l_str} | `{rid}` | {fmt_pct(r['raw_acc'])} | {fmt_pct(r['deep_band_raw_acc'])} | "
                    f"{fmt_pct(r['e2e_acc'])} | {fmt_pct(r['escalation_rate'])} | "
                    f"{fmt_num(r['median_kl_nats'], '.4f')} | {to_mib(r['warm_live_bytes']):.1f} | "
                    f"{r['metal_prefill_peak_delta_mib']:.1f} | {r['prefill_ms']:.1f} | "
                    f"{r['materialize_ms']:.1f} | {fmt_num(r['tpot_ms'], '.2f')} | {fmt_num(r['Q_breakeven'], '.1f')} |"
                )
        lines.append("")

    if "W2" in w and w["W2"]["rows"]:
        lines.append("## 4. W2 Paired Mundane 1-Char Logic Flips (Both A & B Required)")
        lines.append("")
        lines.append("| Row | Paired Flip Raw | Paired Flip E2E | Flips Passed | Overall Raw | Esc% | Med KL | SFH |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for rid, r2 in w["W2"]["rows"].items():
            lines.append(
                f"| `{rid}` | **{fmt_pct(r2['paired_flip_raw_acc'])}** | {fmt_pct(r2['paired_flip_e2e_acc'])} | "
                f"{r2['paired_flips_raw_passed']}/{r2['paired_flips_total']} | {fmt_pct(r2['overall_raw_acc'])} | "
                f"{fmt_pct(r2['escalation_rate'])} | {fmt_num(r2['median_kl_nats'], '.4f')} | {r2['silent_false_holds']} |"
            )
        lines.append("")

    if "W3" in w and w["W3"]["rows"]:
        lines.append("## 5. W3 Bilingual Contracts & `update_diff` Superseded Amendments")
        lines.append("")
        lines.append("| Row | Pre Raw | Post Raw | Superseded Raw | Stale Leaks | Diff+Mat ms | Full Re-Prefill ms | Speedup |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for rid, r3 in w["W3"]["rows"].items():
            lines.append(
                f"| `{rid}` | {fmt_pct(r3['pre_diff']['raw_acc'])} | {fmt_pct(r3['post_diff']['raw_acc'])} | "
                f"**{fmt_pct(r3['superseded_raw_acc'])}** | {r3['stale_value_leaks']} | "
                f"{r3['diff_plus_materialize_ms']:.1f} | {fmt_num(r3['full_kv_reprefill_ms'], '.1f')} | "
                f"{fmt_num(r3['diff_speedup_vs_full_reprefill'], '.2f', 'x')} |"
            )
        lines.append("")

    if "W4" in w and w["W4"]["rows"]:
        lines.append("## 6. W4 Adversarial Noise Flood Immunity")
        lines.append("")
        lines.append("| Row | Pure Noise Shed | Pure Status | Mixed Eff Shed | Clean False Shed | Boundary UUID Recall | |KL_n - KL_c| |")
        lines.append("|---|---:|---|---:|---:|---:|---:|")
        for rid, r4 in w["W4"]["rows"].items():
            w4a = r4.get("w4a_pure_noise")
            w4b = r4["w4b_mixed_flood"]
            p_shed = fmt_pct(w4a["noise_shed_ratio"]) if w4a else "n/a"
            p_stat = f"`{w4a['spill_status']}`" if w4a else "n/a"
            lines.append(
                f"| `{rid}` | {p_shed} | {p_stat} | {fmt_pct(w4b['effective_noise_shed_rate'])} | "
                f"{fmt_pct(w4b['clean_false_shed_ratio'])} | **{fmt_pct(w4b['boundary_uuid_recall'])}** | "
                f"{fmt_num(w4b['kl_noise_delta'], '.4f')} |"
            )
        lines.append("")

    if "W5" in w and w["W5"]["rows"]:
        lines.append("## 7. W5 Non-Vacuous Bloom & Overload Sweep")
        lines.append("")
        lines.append("| Row | K | Evicted | Popcount | Fill | Sat | Decoy FPR | Ret False Esc | Evict Catch | SFH | Status |")
        lines.append("|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|")
        for rid, rd in w["W5"]["rows"].items():
            for k_str, kv in sorted(rd["by_k"].items(), key=lambda x: int(x[0])):
                lines.append(
                    f"| `{rid}` | {kv['K']} | {kv['hippo_spans_evicted']} | {kv['bloom_popcount']} | "
                    f"{kv['bloom_fill_ratio']:.3f} | `{kv['bloom_saturated']}` | "
                    f"{kv['decoy_fpr']:.4f} | {fmt_pct(kv['retained_false_esc_rate'])} | "
                    f"{fmt_pct(kv['evicted_catch_rate'])} | {kv['silent_false_holds']} | `{kv['spill_status']}` |"
                )
        lines.append("")

    if "W6" in w and w["W6"]["rows"]:
        lines.append("## 8. W6 Multi-Session Resident Density & Isolation")
        lines.append("")
        lines.append("| Row | N | Session Acc | Field Acc | Leaks | Iso Parity | Warm Total MiB | Post-Query MiB | Density vs Full |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for rid, r6 in w["W6"]["rows"].items():
            lines.append(
                f"| `{rid}` | {r6['num_sessions']} | {fmt_pct(r6['session_all_match_rate'])} | "
                f"{fmt_pct(r6['field_acc'])} | {r6['cross_session_leaks']} | "
                f"{fmt_pct(r6['isolated_parity_rate'])} | {r6['warm_live_mib_total']:.1f} | "
                f"{r6['metal_post_query_mib']:.1f} | {fmt_num(r6['density_multiplier_vs_full_warm'], '.2f', 'x')} |"
            )
        lines.append("")

    # 9. Automated 7-Gate Verdicts (G1-G7)
    lines.append("## 9. Automated 7-Gate Verdicts (G1-G7)")
    lines.append("")
    lines.append("| Candidate Row | Overall | G1 (Raw/E2E) | G2 (Metal Mem) | G3 (Latency) | G4 (Anti-WP/Sink) | G5 (Bloom) | G6 (Noise) | G7 (Multi-Sess) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for rid, gv in report["gate_verdicts"].items():
        gs = gv["gates"]
        lines.append(
            f"| `{rid}` | **`{gv['overall']}`** | `{gs['G1']['verdict']}` | `{gs['G2']['verdict']}` | "
            f"`{gs['G3']['verdict']}` | `{gs['G4']['verdict']}` | `{gs['G5']['verdict']}` | "
            f"`{gs['G6']['verdict']}` | `{gs['G7']['verdict']}` |"
        )
    lines.append("")

    for rid, gv in report["gate_verdicts"].items():
        lines.append(f"### Gate Details: `{rid}` (`{gv['overall']}`)")
        for gname, gobj in gv["gates"].items():
            summary_parts = [f"{c['name']}={'PASS' if c['passed'] is True else ('FAIL' if c['passed'] is False else 'N/A')} ({c['detail']})" for c in gobj["checks"]]
            lines.append(f"- **{gname} (`{gobj['verdict']}`):** " + "; ".join(summary_parts))
        lines.append("")

    # 10. Kill Criteria Verdict
    lines.append("## 10. Explicit Kill Criteria Verdict")
    lines.append("")
    kc = report["kill_criteria"]
    for sal, d in kc["stage2_ttt_decision"].items():
        lines.append(
            f"- **Stage 2 TTT (`{sal}` — `{d['row4_id']}` vs `{d['row3_id']}`):** **`{d['verdict']}`** — "
            + "; ".join(d["reasons"])
        )
    for sal, d in kc["whole_cls_decision"].items():
        lines.append(
            f"- **Whole CLS Port (`{sal}` — `{d['row3_id']}`):** **`{d['verdict']}`** — "
            f"beat_sink={fmt_num(d['beat_sink_pp'], '+.1f', 'pp')}, "
            f"live_mem_reduction={fmt_num(d['live_mem_reduction_x'], '.2f', 'x')}, "
            f"tpot_speedup={fmt_num(d['decode_tpot_speedup_x'], '.2f', 'x')}, "
            f"esc={fmt_pct(d['within_cap_esc_rate'])}"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Ablation Row Matrix Construction & CLI Entrypoint
# ---------------------------------------------------------------------------


def build_ablation_specs(
    modes: Sequence[str],
    saliences: Sequence[str],
    ttt_layers: int,
    ttt_rank: int,
    row5_ttt_layers: int,
) -> List[AblationSpec]:
    specs: List[AblationSpec] = []
    if "full-kv" in modes:
        specs.append(AblationSpec("row1:full-kv", 1, "full-kv", "hybrid", 0, 0))
    if "sink-recent" in modes:
        specs.append(AblationSpec("row2:sink-recent", 2, "sink-recent", "hybrid", 0, 0))
    if "cls-zero-ttt" in modes:
        for sal in saliences:
            specs.append(AblationSpec(f"row3:cls-zero-ttt:{sal}", 3, "cls-zero-ttt", sal, 0, 0))
    if "cls-ttt" in modes:
        for sal in saliences:
            specs.append(AblationSpec(f"row4:cls-ttt:{sal}", 4, "cls-ttt", sal, ttt_layers, ttt_rank))
        if row5_ttt_layers > 0:
            for sal in saliences:
                specs.append(
                    AblationSpec(f"row5:cls-ttt-full:{sal}", 5, "cls-ttt", sal, row5_ttt_layers, ttt_rank)
                )
    return specs


def verify_corpus_only(args: argparse.Namespace, lengths: Sequence[int], workloads_req: Sequence[str]) -> int:
    """CPU-only verification of all workload builders, anti-wallpaper entropy, KL math & graders."""
    tok = NanoTokenCounter(None, None)
    corpus = RepoCorpus(Path(args.repo_root), tok)
    receipts: Dict[str, Any] = {}

    if "W1" in workloads_req:
        for L in lengths:
            _, ent, probes = build_w1_dataset(corpus, L, args.seed, args.max_tokens)
            receipts[f"W1_L{L}"] = {**ent.to_dict(), "probes": len(probes)}
    if "W2" in workloads_req:
        w2_l = args.w2_length or (4096 if args.quick else 16384)
        _, ent_a, pa = build_w2_dataset(corpus, w2_l, args.seed, "A", args.max_tokens)
        _, ent_b, pb = build_w2_dataset(corpus, w2_l, args.seed, "B", args.max_tokens)
        receipts[f"W2_A_L{w2_l}"] = {**ent_a.to_dict(), "probes": len(pa)}
        receipts[f"W2_B_L{w2_l}"] = {**ent_b.to_dict(), "probes": len(pb)}
    if "W3" in workloads_req:
        w3_l = args.w3_length or (4096 if args.quick else 16384)
        _, diff_t, ent, pre_p, post_p = build_w3_dataset(corpus, w3_l, args.seed, args.max_tokens)
        receipts[f"W3_L{w3_l}"] = {
            **ent.to_dict(),
            "diff_bytes": len(diff_t.encode("utf-8")),
            "pre_probes": len(pre_p),
            "post_probes": len(post_p),
        }
    if "W4" in workloads_req:
        w4_l = args.w4_length or (4096 if args.quick else 16384)
        ds = build_w4_datasets(corpus, w4_l, args.seed, args.max_tokens)
        receipts["W4a_pure_noise"] = ds["w4a_entropy"].to_dict()
        receipts["W4b_clean"] = ds["w4b_clean_entropy"].to_dict()
        receipts["W4b_noisy"] = {
            **ds["w4b_noisy_entropy"].to_dict(),
            "actual_noise_fraction": round(ds["w4b_actual_noise_fraction"], 4),
        }
    if "W5" in workloads_req:
        for k in (8, 24, 48, 200, 600):
            _, ent, kp, tp, dp = build_w5_k_dataset(corpus, k, 20, args.seed, args.max_tokens)
            receipts[f"W5_K{k}"] = {
                **ent.to_dict(),
                "planted": len(kp),
                "tail": len(tp),
                "decoys": len(dp),
            }
    if "W6" in workloads_req:
        n_s = args.w6_sessions or (8 if args.quick else 16)
        l_s = args.w6_length or (4096 if args.quick else 16384)
        with tempfile.TemporaryDirectory(prefix="cls_verify_w6_") as td:
            _, r_list = build_w6_sessions(corpus, n_s, l_s, args.seed, Path(td))
            receipts[f"W6_N{n_s}_L{l_s}"] = {
                "sessions": len(r_list),
                "min_zlib_bpb": round(min(r.zlib_bpb for r in r_list), 4),
                "min_lzma_bpb": round(min(r.lzma_bpb for r in r_list), 4),
                "all_anti_wallpaper_pass": all(r.anti_wallpaper_pass for r in r_list),
            }

    # Quick pure-Python KL + grader self-checks
    kl_same = kl_divergence_nats([1.0, 2.0, -0.5, 0.25], [1.0, 2.0, -0.5, 0.25])
    assert kl_same["kl_nats"] == 0.0 and kl_same["top1_match"] is True
    g_stale = grade_generated_answer("$250,000", "$400,000", "currency", forbidden=("$250,000",))
    assert g_stale["exact_match"] is False and g_stale["stale_leaked"] is True
    g_hedge = grade_generated_answer("It could be true or false.", "true", "boolean")
    assert g_hedge["exact_match"] is False

    print(json.dumps({"verify_corpus_only": "PASS", "receipts": receipts}, indent=2))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Non-Gameable 7-Gate M5 Ultra Benchmark & 5-Row Ablation Suite for O(1) CLS KV Cache"
    )
    p.add_argument("--nano", type=str, default="./zig-out/bin/nano", help="Path to native nano binary")
    p.add_argument(
        "--model",
        type=str,
        default="/Users/voiys/models/LFM3-1.7B-MLX-4bit",
        help="Path to checkpoint directory",
    )
    p.add_argument(
        "--lengths",
        type=str,
        default=None,
        help="CSV context lengths for W1 (default: 4096,16384,32768,65536; --quick: 4096,16384; supports 131072)",
    )
    p.add_argument(
        "--modes",
        type=str,
        default="full-kv,sink-recent,cls-zero-ttt",
        help="CSV modes from full-kv,sink-recent,cls-zero-ttt",
    )
    p.add_argument("--dflash", type=str, default=None, help="Optional DFlash2 draft model directory passthrough")
    p.add_argument("--backend", type=str, default=None, help="Optional CLS backend override (mega|glimmer|nemochonk|cmd)")
    p.add_argument("--backend-cmd", type=str, default=None, help="Optional external backend binary path passthrough")
    p.add_argument(
        "--backend-arg",
        action="append",
        default=[],
        help="Optional repeatable extra argument forwarded to external backend",
    )
    p.add_argument(
        "--salience",
        type=str,
        default="hybrid,intrinsic",
        help="CSV salience modes from hybrid,intrinsic,plugins",
    )
    p.add_argument(
        "--workloads",
        type=str,
        default="all",
        help="CSV subset of W1,W2,W3,W4,W5,W6 or 'all'",
    )
    p.add_argument(
        "--quick",
        action="store_true",
        help="Fast ~2-minute smoke across 4096,16384 (W6 N=8, fewer decoys/drift queries)",
    )
    p.add_argument("--budget", type=int, default=33554432, help="CLS byte budget (default 32 MiB)")
    p.add_argument("--hippo-tokens", type=int, default=1536, help="Hippocampus token cap (default 1536)")
    p.add_argument("--tail-tokens", type=int, default=256, help="Guaranteed recent tail tokens (default 256)")
    p.add_argument("--ttt-layers", type=int, default=4, help="Last-K TTT layers for Row 4 cls-ttt")
    p.add_argument("--ttt-rank", type=int, default=16, help="LoRA rank for cls-ttt")
    p.add_argument(
        "--row5-ttt-layers",
        type=int,
        default=0,
        help="Optional Row 5 full-layer TTT count (0 = disabled)",
    )
    p.add_argument("--max-tokens", type=int, default=32, help="Max generated tokens per probe (default 32)")
    p.add_argument("--w2-length", type=int, default=None, help="Override W2 repo context tokens")
    p.add_argument("--w3-length", type=int, default=None, help="Override W3 contract context tokens")
    p.add_argument("--w4-length", type=int, default=None, help="Override W4 noise context tokens")
    p.add_argument("--w5-hippo-tokens", type=int, default=256, help="Fixed tight Hippocampus cap for W5 Bloom sweep")
    p.add_argument("--w5-tail-tokens", type=int, default=64, help="Fixed tail tokens for W5 Bloom sweep")
    p.add_argument("--w5-decoys", type=int, default=None, help="Unseen decoy query count in W5 (default 1000; --quick 100)")
    p.add_argument("--w6-sessions", type=int, default=None, help="W6 concurrent sessions N (default 16; --quick 8)")
    p.add_argument("--w6-length", type=int, default=None, help="W6 tokens per session (default 16384; --quick 4096)")
    p.add_argument("--w6-isolated-check", type=int, default=None, help="Number of W6 sessions to cross-check isolated")
    p.add_argument("--drift-queries", type=int, default=None, help="Repeated queries for G2 drift check (default 16; --quick 4)")
    p.add_argument("--materialize-budget-ms", type=float, default=None, help="Override G3 materialize ms budget")
    p.add_argument("--seed", type=int, default=20261225, help="Deterministic RNG seed")
    p.add_argument("--repo-root", type=str, default=str(REPO_ROOT_DEFAULT), help="Repo root containing src/ and docs/")
    p.add_argument("--timeout", type=int, default=600, help="Per-command timeout in seconds")
    p.add_argument("--out", type=str, default="/tmp/cls_bench_results.json", help="Output JSON receipt path")
    p.add_argument("--md-out", type=str, default=None, help="Optional Markdown report output path")
    p.add_argument("--keep-tmp", action="store_true", help="Keep temporary workload/logit files")
    p.add_argument(
        "--verify-corpus-only",
        action="store_true",
        help="CPU-only check of real-file haystacks, entropy >= 1.2 b/B, KL math & graders without invoking nano",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # Parse lengths, modes, salience, workloads
    if args.lengths:
        lengths = parse_csv_int(args.lengths)
    elif args.quick:
        lengths = [4096, 16384]
    else:
        lengths = [4096, 16384, 32768, 65536]

    modes = parse_csv_str(args.modes)
    bad_modes = [m for m in modes if m not in VALID_MODES]
    if bad_modes:
        parser.error(f"Invalid --modes: {bad_modes}. Valid: {VALID_MODES}")

    saliences = parse_csv_str(args.salience)
    bad_sal = [s for s in saliences if s not in VALID_SALIENCES]
    if bad_sal:
        parser.error(f"Invalid --salience: {bad_sal}. Valid: {VALID_SALIENCES}")

    if args.workloads.strip().lower() == "all":
        workloads_req = list(ALL_WORKLOADS)
    else:
        workloads_req = [w.upper() for w in parse_csv_str(args.workloads)]
        bad_w = [w for w in workloads_req if w not in ALL_WORKLOADS]
        if bad_w:
            parser.error(f"Invalid --workloads: {bad_w}. Valid: {ALL_WORKLOADS} or 'all'")

    if args.verify_corpus_only:
        return verify_corpus_only(args, lengths, workloads_req)

    nano_bin = Path(args.nano).expanduser()
    if not nano_bin.is_absolute():
        nano_bin = (Path.cwd() / nano_bin).resolve()
    if not (nano_bin.is_file() and os.access(nano_bin, os.X_OK)):
        print(f"ERROR: nano binary not found or not executable: {nano_bin}", file=sys.stderr)
        return 2

    model_dir = Path(args.model).expanduser().resolve()
    if not model_dir.exists():
        print(f"ERROR: model checkpoint path does not exist: {model_dir}", file=sys.stderr)
        return 2

    model_meta = read_model_metadata(model_dir)
    mat_budget_ms = (
        float(args.materialize_budget_ms)
        if args.materialize_budget_ms is not None
        else (G3_MAT_MS_LARGE_MAX if model_meta["is_large_model"] else G3_MAT_MS_SMALL_MAX)
    )

    specs = build_ablation_specs(
        modes=modes,
        saliences=saliences,
        ttt_layers=args.ttt_layers,
        ttt_rank=args.ttt_rank,
        row5_ttt_layers=args.row5_ttt_layers,
    )
    if not specs:
        print("ERROR: No ablation rows selected.", file=sys.stderr)
        return 2

    w2_length = args.w2_length or (4096 if args.quick else (16384 if 16384 in lengths else lengths[0]))
    w3_length = args.w3_length or (4096 if args.quick else (16384 if 16384 in lengths else lengths[0]))
    w4_length = args.w4_length or (4096 if args.quick else (16384 if 16384 in lengths else lengths[0]))
    w5_decoys = args.w5_decoys if args.w5_decoys is not None else (100 if args.quick else 1000)
    w6_sessions = args.w6_sessions if args.w6_sessions is not None else (8 if args.quick else 16)
    w6_length = args.w6_length if args.w6_length is not None else (4096 if args.quick else 16384)
    w6_iso_check = args.w6_isolated_check if args.w6_isolated_check is not None else min(w6_sessions, 8)
    drift_queries = args.drift_queries if args.drift_queries is not None else (4 if args.quick else 16)

    tok_counter = NanoTokenCounter(nano_bin, model_dir, timeout=args.timeout)
    corpus = RepoCorpus(Path(args.repo_root), tok_counter)

    tmp_root = Path(tempfile.mkdtemp(prefix="bench_cls_o1_"))
    t0 = time.perf_counter()
    try:
        runner = NanoClsRunner(
            nano_bin=nano_bin,
            model_dir=model_dir,
            budget_bytes=args.budget,
            hippo_tokens=args.hippo_tokens,
            tail_tokens=args.tail_tokens,
            timeout=args.timeout,
            vocab_size=model_meta["vocab_size"],
            work_dir=tmp_root,
            dflash_dir=args.dflash,
            backend=args.backend,
            backend_cmd=args.backend_cmd,
            backend_args=args.backend_arg,
        )

        workload_results: Dict[str, Any] = {}
        if "W1" in workloads_req:
            workload_results["W1"] = run_w1(
                runner=runner,
                corpus=corpus,
                specs=specs,
                lengths=lengths,
                seed=args.seed,
                max_tokens=args.max_tokens,
                drift_queries=drift_queries,
            )
        if "W2" in workloads_req:
            workload_results["W2"] = run_w2(
                runner=runner,
                corpus=corpus,
                specs=specs,
                target_tokens=w2_length,
                seed=args.seed,
                max_tokens=args.max_tokens,
            )
        if "W3" in workloads_req:
            workload_results["W3"] = run_w3(
                runner=runner,
                corpus=corpus,
                specs=specs,
                target_tokens=w3_length,
                seed=args.seed,
                max_tokens=args.max_tokens,
            )
        if "W4" in workloads_req:
            workload_results["W4"] = run_w4(
                runner=runner,
                corpus=corpus,
                specs=specs,
                target_tokens=w4_length,
                seed=args.seed,
                max_tokens=args.max_tokens,
            )
        if "W5" in workloads_req:
            workload_results["W5"] = run_w5(
                runner=runner,
                corpus=corpus,
                specs=specs,
                k_values=(8, 24, 48, 200, 600),
                num_decoys=w5_decoys,
                w5_hippo_tokens=args.w5_hippo_tokens,
                w5_tail_tokens=args.w5_tail_tokens,
                seed=args.seed,
                max_tokens=args.max_tokens,
            )
        if "W6" in workloads_req:
            workload_results["W6"] = run_w6(
                runner=runner,
                corpus=corpus,
                specs=specs,
                num_sessions=w6_sessions,
                tokens_per_session=w6_length,
                isolated_check_count=w6_iso_check,
                seed=args.seed,
            )

        total_wall_s = time.perf_counter() - t0
        ablation_table = build_ablation_summary(specs, workload_results)
        ablation_by_id = {r["row_id"]: r for r in ablation_table}

        gate_verdicts: Dict[str, Any] = {}
        for spec in specs:
            if spec.is_cls:
                gate_verdicts[spec.row_id] = evaluate_gates_for_candidate(
                    cand_spec=spec,
                    ablation_by_id=ablation_by_id,
                    workloads=workload_results,
                    mat_budget_ms=mat_budget_ms,
                )

        kill_criteria = evaluate_kill_criteria(specs, ablation_by_id, workload_results)

        report: Dict[str, Any] = {
            "schema": SCHEMA_VERSION,
            "meta": {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "nano_bin": str(nano_bin),
                "model": str(model_dir),
                "model_meta": model_meta,
                "repo_root": str(Path(args.repo_root).resolve()),
                "quick": bool(args.quick),
                "lengths": lengths,
                "modes": modes,
                "salience": saliences,
                "workloads": workloads_req,
                "budget_bytes": int(args.budget),
                "hippo_tokens": int(args.hippo_tokens),
                "tail_tokens": int(args.tail_tokens),
                "ttt_layers": int(args.ttt_layers),
                "ttt_rank": int(args.ttt_rank),
                "max_tokens": int(args.max_tokens),
                "materialize_budget_ms": mat_budget_ms,
                "seed": int(args.seed),
                "total_subprocesses": runner.total_subprocesses,
                "total_wall_seconds": round(total_wall_s, 3),
                "tmp_dir": str(tmp_root) if args.keep_tmp else None,
            },
            "ablation_table": ablation_table,
            "gate_verdicts": gate_verdicts,
            "kill_criteria": kill_criteria,
            "workloads": workload_results,
        }

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        md = render_markdown_report(report)
        if args.md_out:
            md_path = Path(args.md_out)
            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text(md + "\n", encoding="utf-8")

        print(md)
        log(f"Full JSON receipt written to {out_path}")
        return 0
    finally:
        if not args.keep_tmp:
            shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
