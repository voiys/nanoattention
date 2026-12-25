#!/usr/bin/env python3
"""End-to-end parity verification of `nano-ideogram` against `ideogram4.6`.

Verification suites (run with `--suite all|bf16|diffusers|fp8|fullscale|tokenizer|snapback`):
  1. bf16      Tiny full-pipeline BF16 fused QKV (T2I and 2-ref I2I, with/without snapback);
               re-run with NANO_METAL4=0 when `--env-m3` is set or inside `--suite all`.
  2. diffusers Tiny full-pipeline BF16 using sharded transformer weights with split
               `to_q/to_k/to_v`/`to_out.0`, diffusers VAE keys (2D mid-attn weights),
               diffusers VAE config aliases, and `model.layers.*` text-encoder prefix.
  3. fp8       Tiny full-pipeline weight-only FP8 e4m3fn + per-row f32 `.weight_scale`
               for transformer attention/MLP/`llm_cond_proj` and text-encoder linears.
  4. fullscale Real Ideogram 4.6 dev DiT dims (emb_dim=4608, num_heads=18, head_dim=256,
               intermediate_size=12288, adanln_dim=512, mrope_section=(24,20,20),
               num_layers=2) at 1024x1024 (4096 image tokens, 32 text tokens, L=4128).
  5. tokenizer Real Qwen3-VL-8B-Instruct tokenizer exact ID parity on 24 tricky strings,
               both `add_generation_prompt=True` and `False`.
  6. snapback  Direct parity against `ideogram4.snapback.diff_snapback` (EDT + LAB shade match).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import AutoTokenizer, Qwen3VLConfig, Qwen3VLModel


def _bootstrap_ideogram4(ref_repo: Path) -> dict[str, Any]:
  """Import official `ideogram4` submodules without pulling unused optional deps."""
  src_root = ref_repo / "src"
  pkg_dir = src_root / "ideogram4"
  if not pkg_dir.is_dir():
    raise FileNotFoundError(f"ideogram4 source package not found at {pkg_dir}")

  if "ideogram4" not in sys.modules:
    # `ideogram4/__init__.py` imports `lora_magic_prompt` -> `requests`, which
    # is unused for inference verification. Register the package namespace only.
    pkg = types.ModuleType("ideogram4")
    pkg.__path__ = [str(pkg_dir)]
    sys.modules["ideogram4"] = pkg

  if "bitsandbytes" not in sys.modules:
    class _MissingBnb:
      def __getattr__(self, name: str) -> Any:
        raise RuntimeError(
          f"bitsandbytes.{name} was accessed, but bitsandbytes is not installed"
        )

    bnb = types.ModuleType("bitsandbytes")
    bnb.nn = _MissingBnb()  # type: ignore[attr-defined]
    sys.modules["bitsandbytes"] = bnb

  from ideogram4.autoencoder import (
    AutoEncoder,
    AutoEncoderParams,
    convert_diffusers_state_dict,
  )
  from ideogram4.constants import (
    IMAGE_POSITION_OFFSET,
    INPUT_IMAGE_LATENT_INDICATOR,
    LLM_TOKEN_INDICATOR,
    OUTPUT_IMAGE_INDICATOR,
    QWEN3_VL_ACTIVATION_LAYERS,
    SEQUENCE_PADDING_INDICATOR,
  )
  from ideogram4.modeling_ideogram4_6 import Ideogram4_6Config, Ideogram4_6Transformer
  from ideogram4.pipeline_ideogram4_6 import (
    Ideogram4_6Pipeline,
    Ideogram4_6PipelineConfig,
    _build_transformer,
    _fuse_diffusers_attention_keys,
  )
  from ideogram4.quantized_loading import (
    FP8_SCALE_SUFFIX,
    FP8_TEXT_ENCODER_CONFIG_FLAG,
    load_fp8_state_dict,
    quantize_weight_to_fp8,
    swap_linears_to_fp8,
  )
  from ideogram4.scheduler import get_schedule_for_resolution, make_step_intervals
  from ideogram4.snapback import diff_snapback

  return {
    "AutoEncoder": AutoEncoder,
    "AutoEncoderParams": AutoEncoderParams,
    "convert_diffusers_state_dict": convert_diffusers_state_dict,
    "IMAGE_POSITION_OFFSET": IMAGE_POSITION_OFFSET,
    "INPUT_IMAGE_LATENT_INDICATOR": INPUT_IMAGE_LATENT_INDICATOR,
    "LLM_TOKEN_INDICATOR": LLM_TOKEN_INDICATOR,
    "OUTPUT_IMAGE_INDICATOR": OUTPUT_IMAGE_INDICATOR,
    "QWEN3_VL_ACTIVATION_LAYERS": QWEN3_VL_ACTIVATION_LAYERS,
    "SEQUENCE_PADDING_INDICATOR": SEQUENCE_PADDING_INDICATOR,
    "Ideogram4_6Config": Ideogram4_6Config,
    "Ideogram4_6Transformer": Ideogram4_6Transformer,
    "Ideogram4_6Pipeline": Ideogram4_6Pipeline,
    "Ideogram4_6PipelineConfig": Ideogram4_6PipelineConfig,
    "_build_transformer": _build_transformer,
    "_fuse_diffusers_attention_keys": _fuse_diffusers_attention_keys,
    "FP8_SCALE_SUFFIX": FP8_SCALE_SUFFIX,
    "FP8_TEXT_ENCODER_CONFIG_FLAG": FP8_TEXT_ENCODER_CONFIG_FLAG,
    "load_fp8_state_dict": load_fp8_state_dict,
    "quantize_weight_to_fp8": quantize_weight_to_fp8,
    "swap_linears_to_fp8": swap_linears_to_fp8,
    "get_schedule_for_resolution": get_schedule_for_resolution,
    "make_step_intervals": make_step_intervals,
    "diff_snapback": diff_snapback,
  }


@dataclass(frozen=True)
class FloatTol:
  max_abs: float
  mean_abs: float
  min_cosine: float = 0.999


@dataclass(frozen=True)
class ImageTol:
  max_abs: int
  mean_abs: float


LLM_TOL = FloatTol(max_abs=0.5, mean_abs=0.05, min_cosine=0.999)
REF_LATENT_TOL = FloatTol(max_abs=0.1, mean_abs=0.01, min_cosine=0.999)
DIT_V_TOL = FloatTol(max_abs=0.1, mean_abs=0.01, min_cosine=0.999)
FINAL_LATENT_TOL = FloatTol(max_abs=0.1, mean_abs=0.01, min_cosine=0.999)
DECODED_IMG_TOL = ImageTol(max_abs=10, mean_abs=2.0)
SNAPBACK_TOL = ImageTol(max_abs=2, mean_abs=0.3)

T2I_PROMPT = "a crisp blue square over a red circle"
I2I_PROMPT = "keep the layout and add a small yellow star"

# Exact token parity cases for Qwen3-VL-8B-Instruct tokenizer.
TOKENIZER_CASES: list[tuple[str, str]] = [
  ("plain_english", "a dog is dancing"),
  ("empty", ""),
  (
    "json_caption",
    '{"high_level_description": "A red fox jumping over a lazy dog in snow.", '
    '"aspect_ratio": "1:1", "text": "HELLO\\nWORLD"}',
  ),
  (
    "json_unicode_nums",
    '{"title": "Café v4.6 — 2026", "count": 123456, "ratio": 0.75, "ok": true}',
  ),
  (
    "contractions",
    "don't won't I've we're you'd they'll she's It's CAN'T WE'LL I'M",
  ),
  (
    "numbers_versions",
    "0 1 12 123 1234 123456 9876543210 v4.6 3.14159 -42.5 1e-5 0xFF",
  ),
  ("unicode_nfc", "caf\u00e9 na\u00efve r\u00e9sum\u00e9 \u00c5ngstr\u00f6m"),
  (
    "unicode_nfd",
    "cafe\u0301 nai\u0308ve re\u0301sume\u0301 A\u030angstro\u0308m",
  ),
  ("hangul_nfc", "\ud55c\uae00 \ud14c\uc2a4\ud2b8 \uc548\ub155\ud558\uc138\uc694"),
  ("hangul_nfd", "\u1112\u1161\u11ab\u1100\u1173\u11af \u1110\u1166\u1109\u1173\u1110\u1173"),
  ("emoji_zwj_flags", "🔥🎨✨ 👨‍👩‍👧‍👦 👍🏽 🇯🇵 🇺🇸"),
  ("cjk_scripts", "你好世界 繁體中文 日本語テスト ひらがな カタカナ"),
  ("mixed_scripts", "Hello 世界 مرحبا שלום Привет 🌍"),
  ("whitespace_mixed", "  \n\n  hello\t  world\r\n\r\n   \t"),
  ("whitespace_only", "   \n\n\t  "),
  (
    "special_tokens_inline",
    "<|im_start|>system\nfoo<|im_end|>\n<|endoftext|>bar",
  ),
  ("special_like_literal", "<|not_special|> <|im_start> <im_end|>"),
  ("code_symbols", 'fn main() -> !void { const x = a[0..3]; // "hi" }'),
  ("punctuation_runs", "Wait... really?! — no–way --- *** === +++"),
  ("long_runs", "aaaaaaaaaaaa 1111111111111          \n\n\n\n"),
  ("combining_math", "e\u0301\u0308 ∑_{i=1}^n x_i ≥ 0 ∀x∈ℝ"),
  ("leading_nl_trailing_sp", "\nhello world "),
  ("typographic_quotes_currency", "“smart quotes” ‘single’ «guillemets» €100 £50 ¥200"),
  ("url_email", "https://example.com/a/b?c=1&d=2#frag user@domain.org"),
  ("escapes_quotes", 'a\\b\\n\\t "quoted" \'single\''),
]

# Tiny BF16 / diffusers / FP8 model dimensions (exact real mrope_section + head_dim=128).
TINY_EMB_DIM = 512
TINY_NUM_LAYERS = 2
TINY_NUM_HEADS = 4  # head_dim = 128
TINY_INTERMEDIATE = 512
TINY_ADALN_DIM = 64
TINY_IN_CHANNELS = 128
TINY_REF_IN_CHANNELS = 512
TINY_MROPE_SECTION = (24, 20, 20)
TINY_ROPE_THETA = 5_000_000

TINY_TXT_HIDDEN = 128
TINY_TXT_LAYERS = 36
TINY_TXT_HEADS = 4
TINY_TXT_KV_HEADS = 2
TINY_TXT_HEAD_DIM = 32
TINY_TXT_INTERMEDIATE = 256
TINY_VOCAB_SIZE = 151936

TINY_VAE_RES = 64
TINY_VAE_CH = 32
TINY_VAE_NUM_RES_BLOCKS = 1

# Full-scale Ideogram 4.6 dev DiT dimensions (head_dim=256).
FULL_EMB_DIM = 4608
FULL_NUM_LAYERS = 2
FULL_NUM_HEADS = 18  # head_dim = 256
FULL_INTERMEDIATE = 12288
FULL_ADALN_DIM = 512
FULL_IMG_SIZE = 1024
FULL_NUM_TEXT = 32


class SuiteResult:
  def __init__(self, name: str) -> None:
    self.name = name
    self.ok = True
    self.checks = 0
    self.failures: list[str] = []

  def record(self, ok: bool, label: str) -> None:
    self.checks += 1
    if not ok:
      self.ok = False
      self.failures.append(label)


def _compare_float(
  res: SuiteResult,
  label: str,
  actual: np.ndarray,
  expected: np.ndarray,
  tol: FloatTol,
) -> None:
  if actual.shape != expected.shape:
    print(
      f"  [FAIL] {label:26s} shape mismatch: actual={actual.shape} expected={expected.shape}"
    )
    res.record(False, label)
    return
  if not np.isfinite(actual).all():
    bad = int((~np.isfinite(actual)).sum())
    print(f"  [FAIL] {label:26s} actual has {bad} non-finite values")
    res.record(False, label)
    return
  if not np.isfinite(expected).all():
    bad = int((~np.isfinite(expected)).sum())
    print(f"  [FAIL] {label:26s} reference has {bad} non-finite values")
    res.record(False, label)
    return

  a = actual.astype(np.float64, copy=False).ravel()
  e = expected.astype(np.float64, copy=False).ravel()
  diff = np.abs(a - e)
  max_abs = float(diff.max()) if diff.size else 0.0
  mean_abs = float(diff.mean()) if diff.size else 0.0
  norm_a = float(np.linalg.norm(a))
  norm_e = float(np.linalg.norm(e))
  if norm_a == 0.0 and norm_e == 0.0:
    cos = 1.0
    rel_l2 = 0.0
  elif norm_a == 0.0 or norm_e == 0.0:
    cos = 0.0
    rel_l2 = float(np.linalg.norm(a - e) / max(norm_e, 1e-12))
  else:
    cos = float(np.dot(a, e) / (norm_a * norm_e))
    rel_l2 = float(np.linalg.norm(a - e) / norm_e)

  ok = (max_abs <= tol.max_abs) and (mean_abs <= tol.mean_abs) and (cos >= tol.min_cosine)
  tag = "PASS" if ok else "FAIL"
  print(
    f"  [{tag}] {label:26s} shape={str(actual.shape):16s} "
    f"max_abs={max_abs:.5g} (<={tol.max_abs}) "
    f"mean_abs={mean_abs:.5g} (<={tol.mean_abs}) "
    f"cos={cos:.6f} (>={tol.min_cosine}) rel_l2={rel_l2:.5g}"
  )
  res.record(ok, label)


def _compare_i32(
  res: SuiteResult,
  label: str,
  actual: np.ndarray,
  expected: np.ndarray,
) -> None:
  if actual.shape != expected.shape:
    print(
      f"  [FAIL] {label:26s} shape mismatch: actual={actual.shape} expected={expected.shape}"
    )
    res.record(False, label)
    return
  mismatches = int((actual != expected).sum())
  ok = mismatches == 0
  tag = "PASS" if ok else "FAIL"
  extra = ""
  if not ok:
    idx = int(np.flatnonzero(actual != expected)[0])
    extra = f" first_diff@{idx}: actual={int(actual.ravel()[idx])} expected={int(expected.ravel()[idx])}"
  print(
    f"  [{tag}] {label:26s} shape={str(actual.shape):16s} mismatches={mismatches}{extra}"
  )
  res.record(ok, label)


def _compare_u8_image(
  res: SuiteResult,
  label: str,
  actual: np.ndarray,
  expected: np.ndarray,
  tol: ImageTol,
) -> None:
  if actual.shape != expected.shape:
    print(
      f"  [FAIL] {label:26s} shape mismatch: actual={actual.shape} expected={expected.shape}"
    )
    res.record(False, label)
    return
  diff = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
  max_abs = int(diff.max()) if diff.size else 0
  mean_abs = float(diff.mean()) if diff.size else 0.0
  ok = (max_abs <= tol.max_abs) and (mean_abs <= tol.mean_abs)
  tag = "PASS" if ok else "FAIL"
  print(
    f"  [{tag}] {label:26s} shape={str(actual.shape):16s} "
    f"max_abs={max_abs} (<={tol.max_abs}) "
    f"mean_abs={mean_abs:.4f} ({mean_abs / 255.0:.5f}/1, <={tol.mean_abs})"
  )
  res.record(ok, label)


def _load_raw(path: Path, dtype: np.dtype) -> np.ndarray:
  if not path.is_file():
    raise FileNotFoundError(f"expected dump file missing: {path}")
  return np.fromfile(path, dtype=dtype)


def _save_raw_f32(path: Path, tensor: torch.Tensor) -> None:
  arr = np.ascontiguousarray(tensor.detach().cpu().to(torch.float32).numpy(), dtype="<f4")
  arr.tofile(path)


def _save_single_safetensors(path: Path, state_dict: dict[str, torch.Tensor]) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  clean = {k: v.detach().contiguous().cpu() for k, v in state_dict.items()}
  save_file(clean, str(path))


def _save_sharded_safetensors(
  out_dir: Path,
  basename: str,
  state_dict: dict[str, torch.Tensor],
  num_shards: int = 2,
) -> None:
  out_dir.mkdir(parents=True, exist_ok=True)
  keys = sorted(state_dict.keys())
  if len(keys) < num_shards:
    raise ValueError(f"cannot split {len(keys)} tensors into {num_shards} shards")

  chunks: list[list[str]] = [[] for _ in range(num_shards)]
  for i, key in enumerate(keys):
    chunks[i % num_shards].append(key)

  weight_map: dict[str, str] = {}
  total_size = 0
  for idx, chunk in enumerate(chunks, start=1):
    shard_name = f"{basename}-{idx:05d}-of-{num_shards:05d}.safetensors"
    shard_tensors = {k: state_dict[k].detach().contiguous().cpu() for k in chunk}
    for k, t in shard_tensors.items():
      weight_map[k] = shard_name
      total_size += t.numel() * t.element_size()
    save_file(shard_tensors, str(out_dir / shard_name))

  index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
  (out_dir / f"{basename}.safetensors.index.json").write_text(
    json.dumps(index, indent=2)
  )


def _run_binary(
  binary: Path,
  args: list[str],
  *,
  env_overrides: dict[str, str] | None = None,
) -> float:
  env = os.environ.copy()
  if env_overrides:
    env.update(env_overrides)
  cmd = [str(binary), *args]
  t0 = time.perf_counter()
  proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
  elapsed = time.perf_counter() - t0
  if proc.returncode != 0:
    print(f"COMMAND FAILED (exit {proc.returncode}, {elapsed:.2f}s): {' '.join(cmd)}")
    if proc.stdout:
      print("--- stdout ---")
      print(proc.stdout.rstrip())
    if proc.stderr:
      print("--- stderr ---")
      print(proc.stderr.rstrip())
    raise RuntimeError(f"nano-ideogram exited with code {proc.returncode}")
  return elapsed


def _transformer_config_dict(cfg: Any) -> dict[str, Any]:
  return {
    "emb_dim": int(cfg.emb_dim),
    "num_layers": int(cfg.num_layers),
    "num_heads": int(cfg.num_heads),
    "intermediate_size": int(cfg.intermediate_size),
    "adanln_dim": int(cfg.adanln_dim),
    "in_channels": int(cfg.in_channels),
    "ref_in_channels": int(cfg.ref_in_channels),
    "llm_features_dim": int(cfg.llm_features_dim),
    "rope_theta": float(cfg.rope_theta),
    "mrope_section": [int(x) for x in cfg.mrope_section],
    "norm_eps": float(cfg.norm_eps),
  }


def _vae_config_dict(params: Any, *, diffusers_aliases: bool = False) -> dict[str, Any]:
  if diffusers_aliases:
    return {
      "sample_size": int(params.resolution),
      "in_channels": int(params.in_channels),
      "out_channels": int(params.out_ch),
      "block_out_channels": [int(params.ch * m) for m in params.ch_mult],
      "layers_per_block": int(params.num_res_blocks),
      "latent_channels": int(params.z_channels),
    }
  return {
    "resolution": int(params.resolution),
    "in_channels": int(params.in_channels),
    "ch": int(params.ch),
    "out_ch": int(params.out_ch),
    "ch_mult": [int(m) for m in params.ch_mult],
    "num_res_blocks": int(params.num_res_blocks),
    "z_channels": int(params.z_channels),
  }


def _text_encoder_config_dict(
  text_cfg: Qwen3VLConfig,
  *,
  rope_theta: float,
  fp8_flag_name: str | None = None,
  fp8: bool = False,
) -> dict[str, Any]:
  d = text_cfg.to_dict()
  d["text_config"]["rope_theta"] = float(rope_theta)
  if fp8 and fp8_flag_name:
    d[fp8_flag_name] = True
  return d


def _build_tiny_configs(mod: dict[str, Any]) -> tuple[Any, Qwen3VLConfig, Any]:
  t_cfg = mod["Ideogram4_6Config"](
    emb_dim=TINY_EMB_DIM,
    num_layers=TINY_NUM_LAYERS,
    num_heads=TINY_NUM_HEADS,
    intermediate_size=TINY_INTERMEDIATE,
    adanln_dim=TINY_ADALN_DIM,
    in_channels=TINY_IN_CHANNELS,
    ref_in_channels=TINY_REF_IN_CHANNELS,
    llm_features_dim=TINY_TXT_HIDDEN * len(mod["QWEN3_VL_ACTIVATION_LAYERS"]),
    rope_theta=TINY_ROPE_THETA,
    mrope_section=TINY_MROPE_SECTION,
    norm_eps=1e-5,
  )
  q_cfg = Qwen3VLConfig(
    text_config={
      "hidden_size": TINY_TXT_HIDDEN,
      "num_hidden_layers": TINY_TXT_LAYERS,
      "num_attention_heads": TINY_TXT_HEADS,
      "num_key_value_heads": TINY_TXT_KV_HEADS,
      "head_dim": TINY_TXT_HEAD_DIM,
      "intermediate_size": TINY_TXT_INTERMEDIATE,
      "vocab_size": TINY_VOCAB_SIZE,
      "max_position_embeddings": 256,
      "rms_norm_eps": 1e-6,
      "rope_parameters": {
        "rope_theta": float(TINY_ROPE_THETA),
        "rope_type": "default",
      },
    },
    vision_config={
      "hidden_size": 16,
      "depth": 1,
      "num_heads": 2,
      "intermediate_size": 32,
      "out_hidden_size": TINY_TXT_HIDDEN,
      "patch_size": 14,
    },
  )
  vae_params = mod["AutoEncoderParams"](
    resolution=TINY_VAE_RES,
    ch=TINY_VAE_CH,
    num_res_blocks=TINY_VAE_NUM_RES_BLOCKS,
  )
  return t_cfg, q_cfg, vae_params


def _split_transformer_to_diffusers(
  state_dict: dict[str, torch.Tensor],
  num_layers: int,
  fuse_fn: Any,
) -> dict[str, torch.Tensor]:
  """Inverse of `_fuse_diffusers_attention_keys`: split `qkv` -> `to_q/to_k/to_v`, `o` -> `to_out.0`."""
  out: dict[str, torch.Tensor] = {}
  qkv_count = 0
  o_count = 0
  for key, tensor in state_dict.items():
    if key.endswith(".attention.qkv.weight"):
      base = key[: -len(".attention.qkv.weight")]
      q, k, v = tensor.chunk(3, dim=0)
      out[f"{base}.attention.to_q.weight"] = q.contiguous()
      out[f"{base}.attention.to_k.weight"] = k.contiguous()
      out[f"{base}.attention.to_v.weight"] = v.contiguous()
      qkv_count += 1
    elif key.endswith(".attention.o.weight"):
      base = key[: -len(".attention.o.weight")]
      out[f"{base}.attention.to_out.0.weight"] = tensor.contiguous()
      o_count += 1
    else:
      out[key] = tensor.contiguous()

  if qkv_count != num_layers or o_count != num_layers:
    raise AssertionError(
      f"expected {num_layers} qkv and o projections, converted qkv={qkv_count} o={o_count}"
    )
  roundtrip = fuse_fn(dict(out))
  if set(roundtrip.keys()) != set(state_dict.keys()):
    raise AssertionError("diffusers transformer round-trip keys differ")
  for k, orig in state_dict.items():
    if not torch.equal(roundtrip[k], orig):
      raise AssertionError(f"diffusers transformer round-trip mismatch on {k}")
  return out


def _vae_to_diffusers_state_dict(
  state_dict: dict[str, torch.Tensor],
  convert_fn: Any,
  num_resolutions: int = 4,
) -> dict[str, torch.Tensor]:
  """Inverse of `ideogram4.autoencoder.convert_diffusers_state_dict`."""
  out: dict[str, torch.Tensor] = {}
  for key, tensor in state_dict.items():
    dst_key: str | None = None
    if key.startswith("bn."):
      dst_key = key
    elif key.startswith("encoder.quant_conv."):
      dst_key = key.replace("encoder.quant_conv.", "quant_conv.", 1)
    elif key.startswith("decoder.post_quant_conv."):
      dst_key = key.replace("decoder.post_quant_conv.", "post_quant_conv.", 1)
    elif key in ("encoder.norm_out.weight", "encoder.norm_out.bias"):
      dst_key = key.replace(".norm_out.", ".conv_norm_out.", 1)
    elif key in ("decoder.norm_out.weight", "decoder.norm_out.bias"):
      dst_key = key.replace(".norm_out.", ".conv_norm_out.", 1)
    elif key.startswith(
      ("encoder.conv_in.", "encoder.conv_out.", "decoder.conv_in.", "decoder.conv_out.")
    ):
      dst_key = key
    else:
      m = re.match(r"^(encoder|decoder)\.mid\.block_(\d+)\.(.+)$", key)
      if m:
        side, idx, rest = m.group(1), int(m.group(2)), m.group(3)
        rest = rest.replace("nin_shortcut", "conv_shortcut")
        dst_key = f"{side}.mid_block.resnets.{idx - 1}.{rest}"
      else:
        m = re.match(r"^(encoder|decoder)\.mid\.attn_1\.(.+)$", key)
        if m:
          side, rest = m.group(1), m.group(2)
          rest = (
            rest.replace("norm.", "group_norm.")
            .replace("q.", "to_q.")
            .replace("k.", "to_k.")
            .replace("v.", "to_v.")
            .replace("proj_out.", "to_out.0.")
          )
          dst_key = f"{side}.mid_block.attentions.0.{rest}"
          if dst_key.endswith(".weight") and tensor.ndim == 4 and tensor.shape[2:] == (1, 1):
            tensor = tensor.squeeze(-1).squeeze(-1)
        else:
          m = re.match(r"^encoder\.down\.(\d+)\.block\.(\d+)\.(.+)$", key)
          if m:
            lvl, res_idx, rest = m.group(1), m.group(2), m.group(3)
            rest = rest.replace("nin_shortcut", "conv_shortcut")
            dst_key = f"encoder.down_blocks.{lvl}.resnets.{res_idx}.{rest}"
          else:
            m = re.match(r"^encoder\.down\.(\d+)\.downsample\.conv\.(.+)$", key)
            if m:
              dst_key = f"encoder.down_blocks.{m.group(1)}.downsamplers.0.conv.{m.group(2)}"
            else:
              m = re.match(r"^decoder\.up\.(\d+)\.block\.(\d+)\.(.+)$", key)
              if m:
                lvl, res_idx, rest = int(m.group(1)), m.group(2), m.group(3)
                rest = rest.replace("nin_shortcut", "conv_shortcut")
                dst_key = (
                  f"decoder.up_blocks.{num_resolutions - 1 - lvl}.resnets.{res_idx}.{rest}"
                )
              else:
                m = re.match(r"^decoder\.up\.(\d+)\.upsample\.conv\.(.+)$", key)
                if m:
                  lvl = int(m.group(1))
                  dst_key = (
                    f"decoder.up_blocks.{num_resolutions - 1 - lvl}.upsamplers.0.conv.{m.group(2)}"
                  )

    if dst_key is None:
      raise KeyError(f"cannot map native VAE key to diffusers layout: {key}")
    out[dst_key] = tensor.contiguous()

  roundtrip = convert_fn(dict(out))
  if set(roundtrip.keys()) != set(state_dict.keys()):
    raise AssertionError("diffusers VAE round-trip keys differ")
  for k, orig in state_dict.items():
    if not torch.equal(roundtrip[k], orig):
      raise AssertionError(f"diffusers VAE round-trip mismatch on {k}")
  return out


def _rewrite_text_encoder_to_model_prefix(
  state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
  out: dict[str, torch.Tensor] = {}
  replaced = 0
  for key, tensor in state_dict.items():
    if key.startswith("language_model."):
      out["model." + key[len("language_model.") :]] = tensor.contiguous()
      replaced += 1
  if replaced == 0:
    raise AssertionError("no language_model.* keys found in text_encoder state dict")
  return out


def _quantize_transformer_fp8(
  state_dict: dict[str, torch.Tensor],
  num_layers: int,
  quantize_fn: Any,
  scale_suffix: str,
) -> dict[str, torch.Tensor]:
  target_re = re.compile(
    r"^(layers\.\d+\.(attention\.(qkv|o)|feed_forward\.(w1|w2|w3))|llm_cond_proj)\.weight$"
  )
  out: dict[str, torch.Tensor] = {}
  quantized = 0
  for key, tensor in state_dict.items():
    if target_re.match(key):
      q, s = quantize_fn(tensor)
      out[key] = q
      out[key[: -len(".weight")] + scale_suffix] = s
      quantized += 1
    else:
      out[key] = tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor
  expected = num_layers * 5 + 1
  if quantized != expected:
    raise AssertionError(f"expected {expected} FP8 transformer weights, got {quantized}")
  return out


def _quantize_text_encoder_fp8(
  state_dict: dict[str, torch.Tensor],
  num_layers: int,
  quantize_fn: Any,
  scale_suffix: str,
) -> dict[str, torch.Tensor]:
  target_re = re.compile(
    r"^language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))\.weight$"
  )
  out: dict[str, torch.Tensor] = {}
  quantized = 0
  for key, tensor in state_dict.items():
    if target_re.match(key):
      q, s = quantize_fn(tensor)
      out[key] = q
      out[key[: -len(".weight")] + scale_suffix] = s
      quantized += 1
    else:
      out[key] = tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor
  expected = num_layers * 7
  if quantized != expected:
    raise AssertionError(f"expected {expected} FP8 text_encoder weights, got {quantized}")
  return out


def _write_model_dir(
  model_dir: Path,
  *,
  tok_dir: Path,
  transformer_cfg_dict: dict[str, Any],
  transformer_sd: dict[str, torch.Tensor],
  vae_cfg_dict: dict[str, Any],
  vae_sd: dict[str, torch.Tensor],
  text_cfg_dict: dict[str, Any],
  text_sd: dict[str, torch.Tensor],
  shard_transformer: bool = False,
) -> None:
  t_dir = model_dir / "transformer"
  v_dir = model_dir / "vae"
  e_dir = model_dir / "text_encoder"
  k_dir = model_dir / "tokenizer"
  for d in (t_dir, v_dir, e_dir, k_dir):
    d.mkdir(parents=True, exist_ok=True)

  (t_dir / "config.json").write_text(json.dumps(transformer_cfg_dict, indent=2))
  if shard_transformer:
    _save_sharded_safetensors(t_dir, "diffusion_pytorch_model", transformer_sd, num_shards=2)
  else:
    _save_single_safetensors(t_dir / "diffusion_pytorch_model.safetensors", transformer_sd)

  (v_dir / "config.json").write_text(json.dumps(vae_cfg_dict, indent=2))
  _save_single_safetensors(v_dir / "diffusion_pytorch_model.safetensors", vae_sd)

  (e_dir / "config.json").write_text(json.dumps(text_cfg_dict, indent=2))
  _save_single_safetensors(e_dir / "model.safetensors", text_sd)

  tok_json = tok_dir / "tokenizer.json"
  if not tok_json.is_file():
    raise FileNotFoundError(f"tokenizer.json not found at {tok_json}")
  shutil.copy2(tok_json, k_dir / "tokenizer.json")


def _make_synthetic_rgb(width: int, height: int, seed: int) -> Image.Image:
  rng = np.random.default_rng(seed)
  yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
  r = (xx / max(width - 1, 1)) * 200.0 + 20.0
  g = (yy / max(height - 1, 1)) * 180.0 + 30.0
  b = 128.0 + 60.0 * np.sin(xx * 0.17 + seed) * np.cos(yy * 0.13)
  arr = np.stack([r, g, b], axis=-1) + rng.normal(0.0, 12.0, (height, width, 3))
  # Distinct geometric block so spatial orientation/packing mismatches jump out.
  bw = max(width // 4, 4)
  bh = max(height // 4, 4)
  arr[4 : 4 + bh, 4 : 4 + bw] = [245.0, 40.0, 35.0] if seed % 2 else [30.0, 235.0, 80.0]
  return Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), mode="RGB")


@torch.no_grad()
def _run_pytorch_reference(
  mod: dict[str, Any],
  pipe: Any,
  *,
  prompt: str,
  reference_images: list[Image.Image],
  width: int,
  height: int,
  num_steps: int,
  mu: float,
  std: float,
  alpha: float,
  z0: torch.Tensor,
) -> dict[str, Any]:
  inputs = pipe._build_inputs([prompt], [reference_images], height=height, width=width)
  token_ids, num_text = pipe._tokenize(prompt, add_generation_prompt=not reference_images)
  cond_len = int(inputs["cond_len"])
  num_image_tokens = int(inputs["num_image_tokens"])
  grid_h = int(inputs["grid_h"])
  grid_w = int(inputs["grid_w"])

  llm_features = pipe._encode_text(
    inputs["token_ids"], inputs["text_position_ids"], inputs["indicator"]
  )
  schedule = mod["get_schedule_for_resolution"](
    (height, width), known_mean=mu, std=std, alpha=alpha
  )
  step_intervals = mod["make_step_intervals"](num_steps).to(pipe.device)

  latent_dim = pipe.conditional_transformer.config.in_channels
  z = z0.to(device=pipe.device, dtype=torch.float32).clone()
  if tuple(z.shape) != (1, num_image_tokens, latent_dim):
    raise AssertionError(
      f"z0 shape {tuple(z.shape)} != expected {(1, num_image_tokens, latent_dim)}"
    )
  cond_z_padding = torch.zeros(1, cond_len, latent_dim, dtype=torch.float32, device=pipe.device)

  dit_step0_v: torch.Tensor | None = None
  for i in range(num_steps - 1, -1, -1):
    t_val = float(schedule(step_intervals[i + 1].unsqueeze(0)).item())
    s_val = float(schedule(step_intervals[i].unsqueeze(0)).item())
    t = torch.full((1,), t_val, dtype=torch.float32, device=pipe.device)
    packed_z = torch.cat([cond_z_padding, z], dim=1)
    out = pipe.conditional_transformer(
      llm_features=llm_features,
      x=packed_z,
      ref_latents=inputs["ref_latents"],
      t=t,
      position_ids=inputs["position_ids"],
      segment_ids=inputs["segment_ids"],
      indicator=inputs["indicator"],
    )
    v = out[:, cond_len:]
    if dit_step0_v is None:
      dit_step0_v = v.detach().cpu().to(torch.float32).clone()
    z = z + v * (s_val - t_val)

  assert dit_step0_v is not None
  raw_pil = pipe._decode(z, grid_h=grid_h, grid_w=grid_w)[0]
  snapped_pil = (
    mod["diff_snapback"](raw_pil, reference_images[0])
    if reference_images and raw_pil.size == reference_images[0].size
    else raw_pil
  )

  return {
    "token_ids": token_ids.cpu().tolist(),
    "num_text": num_text,
    "cond_len": cond_len,
    "total_seq_len": cond_len + num_image_tokens,
    "num_image_tokens": num_image_tokens,
    "num_ref_tokens": cond_len - num_text,
    "llm_features": llm_features.detach().cpu().to(torch.float32),
    "ref_latents": inputs["ref_latents"].detach().cpu().to(torch.float32),
    "position_ids": inputs["position_ids"].detach().cpu().to(torch.int32),
    "indicator": inputs["indicator"].detach().cpu().to(torch.int32),
    "dit_step0_v": dit_step0_v,
    "final_latents": z.detach().cpu().to(torch.float32),
    "raw_rgb": np.asarray(raw_pil, dtype=np.uint8),
    "snapped_rgb": np.asarray(snapped_pil, dtype=np.uint8),
  }


def _check_llm_dump(
  res: SuiteResult,
  label: str,
  raw_path: Path,
  ref: dict[str, Any],
) -> None:
  actual_flat = _load_raw(raw_path, np.dtype("<f4"))
  llm_full = ref["llm_features"][0].numpy()
  total_seq_len, llm_dim = llm_full.shape
  cond_len = ref["cond_len"]
  num_text = ref["num_text"]
  if actual_flat.size == total_seq_len * llm_dim:
    _compare_float(res, label, actual_flat.reshape(total_seq_len, llm_dim), llm_full, LLM_TOL)
  elif actual_flat.size == cond_len * llm_dim:
    _compare_float(
      res, f"{label}[cond]", actual_flat.reshape(cond_len, llm_dim), llm_full[:cond_len], LLM_TOL
    )
  elif actual_flat.size == num_text * llm_dim:
    _compare_float(
      res, f"{label}[text]", actual_flat.reshape(num_text, llm_dim), llm_full[:num_text], LLM_TOL
    )
  else:
    print(
      f"  [FAIL] {label:26s} unexpected size {actual_flat.size} "
      f"(expected {num_text}*{llm_dim}, {cond_len}*{llm_dim}, or {total_seq_len}*{llm_dim})"
    )
    res.record(False, label)


def _check_ref_latents_dump(
  res: SuiteResult,
  label: str,
  raw_path: Path,
  ref: dict[str, Any],
) -> None:
  actual_flat = _load_raw(raw_path, np.dtype("<f4"))
  ref_full = ref["ref_latents"][0].numpy()
  total_seq_len, ref_dim = ref_full.shape
  num_ref = ref["num_ref_tokens"]
  num_text = ref["num_text"]
  cond_len = ref["cond_len"]
  if actual_flat.size == total_seq_len * ref_dim:
    _compare_float(res, label, actual_flat.reshape(total_seq_len, ref_dim), ref_full, REF_LATENT_TOL)
  elif actual_flat.size == num_ref * ref_dim:
    _compare_float(
      res,
      f"{label}[refs]",
      actual_flat.reshape(num_ref, ref_dim),
      ref_full[num_text:cond_len],
      REF_LATENT_TOL,
    )
  else:
    print(
      f"  [FAIL] {label:26s} unexpected size {actual_flat.size} "
      f"(expected {num_ref}*{ref_dim} or {total_seq_len}*{ref_dim})"
    )
    res.record(False, label)


def _compare_stage_dumps(
  res: SuiteResult,
  prefix: str,
  dump_dir: Path,
  out_png: Path,
  ref: dict[str, Any],
  *,
  expect_refs: bool,
  height: int,
  width: int,
) -> None:
  total_seq_len = ref["total_seq_len"]
  num_img = ref["num_image_tokens"]
  latent_dim = ref["final_latents"].shape[-1]

  if expect_refs:
    _check_ref_latents_dump(res, f"{prefix}.ref_latents", dump_dir / "ref_latents.f32", ref)
    pos_actual = _load_raw(dump_dir / "position_ids.i32", np.dtype("<i4"))
    if pos_actual.size == total_seq_len * 3:
      _compare_i32(
        res,
        f"{prefix}.position_ids",
        pos_actual.reshape(total_seq_len, 3),
        ref["position_ids"][0].numpy(),
      )
    else:
      print(
        f"  [FAIL] {prefix}.position_ids unexpected size {pos_actual.size} (expected {total_seq_len * 3})"
      )
      res.record(False, f"{prefix}.position_ids")
    ind_actual = _load_raw(dump_dir / "indicator.i32", np.dtype("<i4"))
    _compare_i32(res, f"{prefix}.indicator", ind_actual, ref["indicator"][0].numpy())

  _check_llm_dump(res, f"{prefix}.llm_features", dump_dir / "llm_features.f32", ref)

  v_actual = _load_raw(dump_dir / "dit_step0_v.f32", np.dtype("<f4"))
  if v_actual.size == num_img * latent_dim:
    _compare_float(
      res,
      f"{prefix}.dit_step0_v",
      v_actual.reshape(num_img, latent_dim),
      ref["dit_step0_v"][0].numpy(),
      DIT_V_TOL,
    )
  else:
    print(
      f"  [FAIL] {prefix}.dit_step0_v unexpected size {v_actual.size} (expected {num_img * latent_dim})"
    )
    res.record(False, f"{prefix}.dit_step0_v")

  z_actual = _load_raw(dump_dir / "final_latents.f32", np.dtype("<f4"))
  if z_actual.size == num_img * latent_dim:
    _compare_float(
      res,
      f"{prefix}.final_latents",
      z_actual.reshape(num_img, latent_dim),
      ref["final_latents"][0].numpy(),
      FINAL_LATENT_TOL,
    )
  else:
    print(
      f"  [FAIL] {prefix}.final_latents unexpected size {z_actual.size} (expected {num_img * latent_dim})"
    )
    res.record(False, f"{prefix}.final_latents")

  rgb_actual = _load_raw(dump_dir / "decoded_rgb.u8", np.dtype(np.uint8))
  if rgb_actual.size == height * width * 3:
    _compare_u8_image(
      res,
      f"{prefix}.decoded_rgb",
      rgb_actual.reshape(height, width, 3),
      ref["raw_rgb"],
      DECODED_IMG_TOL,
    )
  else:
    print(
      f"  [FAIL] {prefix}.decoded_rgb unexpected size {rgb_actual.size} (expected {height * width * 3})"
    )
    res.record(False, f"{prefix}.decoded_rgb")

  png_actual = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.uint8)
  _compare_u8_image(res, f"{prefix}.out_png", png_actual, ref["raw_rgb"], DECODED_IMG_TOL)


def _create_tiny_bundle(
  mod: dict[str, Any],
  tok_dir: Path,
  device: torch.device,
) -> dict[str, Any]:
  """Build tiny BF16 transformer, Qwen3-VL text encoder, Flux2 VAE, and reference runs."""
  t_cfg, q_cfg, vae_params = _build_tiny_configs(mod)
  tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))

  torch.manual_seed(1234)
  raw_transformer_sd = {
    k: v.detach().clone() for k, v in mod["Ideogram4_6Transformer"](t_cfg).state_dict().items()
  }
  transformer_bf16_sd = {
    k: v.to(torch.bfloat16) if v.is_floating_point() else v.clone()
    for k, v in raw_transformer_sd.items()
  }

  torch.manual_seed(2345)
  raw_text_sd = {k: v.detach().clone() for k, v in Qwen3VLModel(q_cfg).state_dict().items()}
  text_bf16_sd = {
    k: v.to(torch.bfloat16) if v.is_floating_point() else v.clone()
    for k, v in raw_text_sd.items()
  }

  torch.manual_seed(3456)
  raw_vae_sd = {k: v.detach().clone() for k, v in mod["AutoEncoder"](vae_params).state_dict().items()}
  vae_bf16_sd = {
    k: v.to(torch.bfloat16) if v.is_floating_point() else v.clone()
    for k, v in raw_vae_sd.items()
  }

  def build_pipeline(
    t_sd: dict[str, torch.Tensor],
    e_sd: dict[str, torch.Tensor],
    *,
    is_fp8_text: bool = False,
  ) -> Any:
    tr = mod["_build_transformer"](t_cfg, dict(t_sd), device, torch.bfloat16)
    te = Qwen3VLModel(q_cfg)
    if is_fp8_text:
      mod["swap_linears_to_fp8"](te, e_sd, compute_dtype=torch.bfloat16)
      mod["load_fp8_state_dict"](
        te, e_sd, device=device, dtype=torch.bfloat16, assign=True, strict=False
      )
    else:
      te.load_state_dict(e_sd, strict=True)
      te.to(device=device, dtype=torch.bfloat16)
    te.eval()

    ae = mod["AutoEncoder"](vae_params)
    ae.load_state_dict(vae_bf16_sd, strict=True)
    ae.to(device=device, dtype=torch.bfloat16)
    ae.eval()

    return mod["Ideogram4_6Pipeline"](
      conditional_transformer=tr,
      text_encoder=te,
      text_tokenizer=tokenizer,
      autoencoder=ae,
      config=mod["Ideogram4_6PipelineConfig"](min_image_side=64),
      device=device,
      dtype=torch.bfloat16,
    )

  pipe_bf16 = build_pipeline(transformer_bf16_sd, text_bf16_sd, is_fp8_text=False)

  gen = torch.Generator(device="cpu").manual_seed(0)
  z0 = torch.randn(1, 16, TINY_IN_CHANNELS, dtype=torch.float32, generator=gen)
  ref0 = _make_synthetic_rgb(64, 64, seed=101)
  ref1 = _make_synthetic_rgb(96, 64, seed=202)

  t2i_ref = _run_pytorch_reference(
    mod,
    pipe_bf16,
    prompt=T2I_PROMPT,
    reference_images=[],
    width=64,
    height=64,
    num_steps=2,
    mu=1.25,
    std=2.25,
    alpha=0.25,
    z0=z0,
  )
  i2i_ref = _run_pytorch_reference(
    mod,
    pipe_bf16,
    prompt=I2I_PROMPT,
    reference_images=[ref0, ref1],
    width=64,
    height=64,
    num_steps=2,
    mu=1.25,
    std=2.25,
    alpha=0.25,
    z0=z0,
  )

  return {
    "t_cfg": t_cfg,
    "q_cfg": q_cfg,
    "vae_params": vae_params,
    "transformer_bf16_sd": transformer_bf16_sd,
    "text_bf16_sd": text_bf16_sd,
    "vae_bf16_sd": vae_bf16_sd,
    "build_pipeline": build_pipeline,
    "z0": z0,
    "ref0": ref0,
    "ref1": ref1,
    "t2i_ref": t2i_ref,
    "i2i_ref": i2i_ref,
  }


def _run_generate_t2i_and_compare(
  res: SuiteResult,
  binary: Path,
  model_dir: Path,
  work_dir: Path,
  tag: str,
  ref: dict[str, Any],
  z0: torch.Tensor,
  *,
  env_overrides: dict[str, str] | None = None,
) -> None:
  z0_path = work_dir / f"{tag}_z0.f32"
  tok_path = work_dir / f"{tag}_t2i_tokens.json"
  out_png = work_dir / f"{tag}_t2i_out.png"
  dump_dir = work_dir / f"{tag}_t2i_dump"
  dump_dir.mkdir(parents=True, exist_ok=True)
  _save_raw_f32(z0_path, z0)
  tok_path.write_text(json.dumps(ref["token_ids"]))

  elapsed = _run_binary(
    binary,
    [
      "generate",
      "--model", str(model_dir),
      "--prompt", T2I_PROMPT,
      "--output", str(out_png),
      "--width", "64",
      "--height", "64",
      "--steps", "2",
      "--mu", "1.25",
      "--std", "2.25",
      "--alpha", "0.25",
      "--seed", "0",
      "--no-snapback",
      "--min-image-side", "64",
      "--z0-file", str(z0_path),
      "--tokens-file", str(tok_path),
      "--dump-dir", str(dump_dir),
    ],
    env_overrides=env_overrides,
  )
  print(f"  {tag} t2i completed in {elapsed:.2f}s")
  _compare_stage_dumps(res, f"{tag}.t2i", dump_dir, out_png, ref, expect_refs=False, height=64, width=64)


def run_bf16_suite(
  mod: dict[str, Any],
  binary: Path,
  tok_dir: Path,
  bundle: dict[str, Any],
  *,
  run_m3: bool,
) -> SuiteResult:
  print("\n=== Suite: bf16 (tiny BF16 fused QKV, T2I + 2-ref I2I) ===")
  res = SuiteResult("bf16")
  with tempfile.TemporaryDirectory(prefix="ideogram_bf16_") as tmp:
    work = Path(tmp)
    model_dir = work / "model"
    _write_model_dir(
      model_dir,
      tok_dir=tok_dir,
      transformer_cfg_dict=_transformer_config_dict(bundle["t_cfg"]),
      transformer_sd=bundle["transformer_bf16_sd"],
      vae_cfg_dict=_vae_config_dict(bundle["vae_params"], diffusers_aliases=False),
      vae_sd=bundle["vae_bf16_sd"],
      text_cfg_dict=_text_encoder_config_dict(bundle["q_cfg"], rope_theta=TINY_ROPE_THETA),
      text_sd=bundle["text_bf16_sd"],
    )
    ref0_path = work / "ref0.png"
    ref1_path = work / "ref1.png"
    bundle["ref0"].save(ref0_path)
    bundle["ref1"].save(ref1_path)
    z0_path = work / "z0.f32"
    _save_raw_f32(z0_path, bundle["z0"])
    i2i_tok_path = work / "i2i_tokens.json"
    i2i_tok_path.write_text(json.dumps(bundle["i2i_ref"]["token_ids"]))

    modes: list[tuple[str, dict[str, str] | None]] = [("m4", None)]
    if run_m3:
      modes.append(("m3", {"NANO_METAL4": "0"}))

    for mode_name, env_ov in modes:
      print(f"-- bf16 [{mode_name}] --")
      _run_generate_t2i_and_compare(
        res,
        binary,
        model_dir,
        work,
        mode_name,
        bundle["t2i_ref"],
        bundle["z0"],
        env_overrides=env_ov,
      )

      i2i_raw_png = work / f"{mode_name}_i2i_raw.png"
      i2i_raw_dump = work / f"{mode_name}_i2i_dump"
      i2i_raw_dump.mkdir(parents=True, exist_ok=True)
      elapsed_raw = _run_binary(
        binary,
        [
          "generate",
          "--model", str(model_dir),
          "--prompt", I2I_PROMPT,
          "--output", str(i2i_raw_png),
          "--width", "64",
          "--height", "64",
          "--reference-image", str(ref0_path),
          "--reference-image", str(ref1_path),
          "--steps", "2",
          "--mu", "1.25",
          "--std", "2.25",
          "--alpha", "0.25",
          "--seed", "0",
          "--no-snapback",
          "--min-image-side", "64",
          "--z0-file", str(z0_path),
          "--tokens-file", str(i2i_tok_path),
          "--dump-dir", str(i2i_raw_dump),
        ],
        env_overrides=env_ov,
      )
      print(f"  {mode_name} i2i (no-snapback) completed in {elapsed_raw:.2f}s")
      _compare_stage_dumps(
        res,
        f"{mode_name}.i2i_raw",
        i2i_raw_dump,
        i2i_raw_png,
        bundle["i2i_ref"],
        expect_refs=True,
        height=64,
        width=64,
      )

      i2i_snap_png = work / f"{mode_name}_i2i_snap.png"
      elapsed_snap = _run_binary(
        binary,
        [
          "generate",
          "--model", str(model_dir),
          "--prompt", I2I_PROMPT,
          "--output", str(i2i_snap_png),
          "--width", "64",
          "--height", "64",
          "--reference-image", str(ref0_path),
          "--reference-image", str(ref1_path),
          "--steps", "2",
          "--mu", "1.25",
          "--std", "2.25",
          "--alpha", "0.25",
          "--seed", "0",
          "--snapback",
          "--min-image-side", "64",
          "--z0-file", str(z0_path),
          "--tokens-file", str(i2i_tok_path),
        ],
        env_overrides=env_ov,
      )
      print(f"  {mode_name} i2i (snapback) completed in {elapsed_snap:.2f}s")
      snap_actual = np.asarray(Image.open(i2i_snap_png).convert("RGB"), dtype=np.uint8)
      _compare_u8_image(
        res,
        f"{mode_name}.i2i_snap.out_png",
        snap_actual,
        bundle["i2i_ref"]["snapped_rgb"],
        DECODED_IMG_TOL,
      )
  return res


def run_diffusers_suite(
  mod: dict[str, Any],
  binary: Path,
  tok_dir: Path,
  bundle: dict[str, Any],
) -> SuiteResult:
  print("\n=== Suite: diffusers (sharded split QKV + diffusers VAE + model.layers.*) ===")
  res = SuiteResult("diffusers")
  tr_diff = _split_transformer_to_diffusers(
    bundle["transformer_bf16_sd"],
    bundle["t_cfg"].num_layers,
    mod["_fuse_diffusers_attention_keys"],
  )
  vae_diff = _vae_to_diffusers_state_dict(
    bundle["vae_bf16_sd"],
    mod["convert_diffusers_state_dict"],
  )
  te_diff = _rewrite_text_encoder_to_model_prefix(bundle["text_bf16_sd"])

  with tempfile.TemporaryDirectory(prefix="ideogram_diffusers_") as tmp:
    work = Path(tmp)
    model_dir = work / "model"
    _write_model_dir(
      model_dir,
      tok_dir=tok_dir,
      transformer_cfg_dict=_transformer_config_dict(bundle["t_cfg"]),
      transformer_sd=tr_diff,
      vae_cfg_dict=_vae_config_dict(bundle["vae_params"], diffusers_aliases=True),
      vae_sd=vae_diff,
      text_cfg_dict=_text_encoder_config_dict(bundle["q_cfg"], rope_theta=TINY_ROPE_THETA),
      text_sd=te_diff,
      shard_transformer=True,
    )
    _run_generate_t2i_and_compare(
      res, binary, model_dir, work, "diffusers", bundle["t2i_ref"], bundle["z0"]
    )
  return res


def run_fp8_suite(
  mod: dict[str, Any],
  binary: Path,
  tok_dir: Path,
  bundle: dict[str, Any],
) -> SuiteResult:
  print("\n=== Suite: fp8 (weight-only e4m3fn + per-row f32 scales) ===")
  res = SuiteResult("fp8")
  tr_fp8 = _quantize_transformer_fp8(
    bundle["transformer_bf16_sd"],
    bundle["t_cfg"].num_layers,
    mod["quantize_weight_to_fp8"],
    mod["FP8_SCALE_SUFFIX"],
  )
  te_fp8 = _quantize_text_encoder_fp8(
    bundle["text_bf16_sd"],
    TINY_TXT_LAYERS,
    mod["quantize_weight_to_fp8"],
    mod["FP8_SCALE_SUFFIX"],
  )
  pipe_fp8 = bundle["build_pipeline"](tr_fp8, te_fp8, is_fp8_text=True)
  fp8_t2i_ref = _run_pytorch_reference(
    mod,
    pipe_fp8,
    prompt=T2I_PROMPT,
    reference_images=[],
    width=64,
    height=64,
    num_steps=2,
    mu=1.25,
    std=2.25,
    alpha=0.25,
    z0=bundle["z0"],
  )

  with tempfile.TemporaryDirectory(prefix="ideogram_fp8_") as tmp:
    work = Path(tmp)
    model_dir = work / "model"
    _write_model_dir(
      model_dir,
      tok_dir=tok_dir,
      transformer_cfg_dict=_transformer_config_dict(bundle["t_cfg"]),
      transformer_sd=tr_fp8,
      vae_cfg_dict=_vae_config_dict(bundle["vae_params"], diffusers_aliases=False),
      vae_sd=bundle["vae_bf16_sd"],
      text_cfg_dict=_text_encoder_config_dict(
        bundle["q_cfg"],
        rope_theta=TINY_ROPE_THETA,
        fp8_flag_name=mod["FP8_TEXT_ENCODER_CONFIG_FLAG"],
        fp8=True,
      ),
      text_sd=te_fp8,
    )
    _run_generate_t2i_and_compare(
      res, binary, model_dir, work, "fp8", fp8_t2i_ref, bundle["z0"]
    )
  return res


@torch.no_grad()
def run_fullscale_suite(
  mod: dict[str, Any],
  binary: Path,
  tok_dir: Path,
  *,
  device_arg: str,
) -> SuiteResult:
  print("\n=== Suite: fullscale (emb_dim=4608, heads=18, head_dim=256, 1024x1024, L=4128) ===")
  res = SuiteResult("fullscale")
  if device_arg == "auto":
    pt_device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
  else:
    pt_device = torch.device(device_arg)
  print(f"  PyTorch reference device: {pt_device} (bfloat16, rotary inv_freq float32)")

  llm_dim = 4096 * len(mod["QWEN3_VL_ACTIVATION_LAYERS"])
  t_cfg = mod["Ideogram4_6Config"](
    emb_dim=FULL_EMB_DIM,
    num_layers=FULL_NUM_LAYERS,
    num_heads=FULL_NUM_HEADS,
    intermediate_size=FULL_INTERMEDIATE,
    adanln_dim=FULL_ADALN_DIM,
    in_channels=TINY_IN_CHANNELS,
    ref_in_channels=TINY_REF_IN_CHANNELS,
    llm_features_dim=llm_dim,
    rope_theta=TINY_ROPE_THETA,
    mrope_section=TINY_MROPE_SECTION,
    norm_eps=1e-5,
  )

  t0 = time.perf_counter()
  torch.manual_seed(9001)
  tr = mod["Ideogram4_6Transformer"](t_cfg)
  rotary_inv_freq = tr.rotary_emb.inv_freq.clone()
  tr.to(dtype=torch.bfloat16)
  tr_sd = {k: v.detach().cpu().clone() for k, v in tr.state_dict().items()}
  tr.to(device=pt_device)
  tr.rotary_emb.inv_freq = rotary_inv_freq.to(pt_device)
  tr.eval()
  print(f"  Built 2-layer full-scale DiT in {time.perf_counter() - t0:.2f}s")

  # Dummy tiny VAE + text_encoder so model dir is structurally complete if inspected.
  _, tiny_q_cfg, tiny_vae_params = _build_tiny_configs(mod)
  torch.manual_seed(9002)
  dummy_vae_sd = {
    k: v.detach().to(torch.bfloat16) if v.is_floating_point() else v.detach().clone()
    for k, v in mod["AutoEncoder"](tiny_vae_params).state_dict().items()
  }
  torch.manual_seed(9003)
  dummy_te_sd = {
    k: v.detach().to(torch.bfloat16) if v.is_floating_point() else v.detach().clone()
    for k, v in Qwen3VLModel(tiny_q_cfg).state_dict().items()
  }

  grid_h = FULL_IMG_SIZE // 16
  grid_w = FULL_IMG_SIZE // 16
  num_image_tokens = grid_h * grid_w  # 4096
  cond_len = FULL_NUM_TEXT  # 32
  total_seq_len = cond_len + num_image_tokens  # 4128

  gen = torch.Generator(device="cpu").manual_seed(42)
  llm_cond = torch.randn(1, cond_len, llm_dim, dtype=torch.float32, generator=gen) * 0.1
  llm_full = torch.zeros(1, total_seq_len, llm_dim, dtype=torch.float32)
  llm_full[:, :cond_len] = llm_cond
  z0 = torch.randn(1, num_image_tokens, TINY_IN_CHANNELS, dtype=torch.float32, generator=gen)
  packed_z = torch.zeros(1, total_seq_len, TINY_IN_CHANNELS, dtype=torch.float32)
  packed_z[:, cond_len:] = z0
  ref_latents = torch.zeros(1, total_seq_len, TINY_REF_IN_CHANNELS, dtype=torch.float32)

  text_pos = torch.arange(cond_len, dtype=torch.long)
  text_pos_3d = torch.stack([text_pos, text_pos, text_pos], dim=1)
  h_idx = torch.arange(grid_h).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
  w_idx = torch.arange(grid_w).view(1, -1).expand(grid_h, grid_w).reshape(-1)
  t_idx = torch.zeros_like(h_idx)
  image_pos = torch.stack([t_idx, h_idx, w_idx], dim=1) + mod["IMAGE_POSITION_OFFSET"]
  position_ids = torch.cat([text_pos_3d, image_pos], dim=0).unsqueeze(0)

  indicator = torch.full((1, total_seq_len), mod["OUTPUT_IMAGE_INDICATOR"], dtype=torch.long)
  indicator[:, :cond_len] = mod["LLM_TOKEN_INDICATOR"]
  segment_ids = torch.ones((1, total_seq_len), dtype=torch.long)

  schedule = mod["get_schedule_for_resolution"](
    (FULL_IMG_SIZE, FULL_IMG_SIZE), known_mean=1.25, std=2.25, alpha=0.25
  )
  step_intervals = mod["make_step_intervals"](1)
  t_val = float(schedule(step_intervals[1].unsqueeze(0)).item())
  t_tensor = torch.full((1,), t_val, dtype=torch.float32, device=pt_device)

  t1 = time.perf_counter()
  out = tr(
    llm_features=llm_full.to(pt_device),
    x=packed_z.to(pt_device),
    ref_latents=ref_latents.to(pt_device),
    t=t_tensor,
    position_ids=position_ids.to(pt_device),
    segment_ids=segment_ids.to(pt_device),
    indicator=indicator.to(pt_device),
  )
  if pt_device.type == "mps":
    torch.mps.synchronize()
  pt_elapsed = time.perf_counter() - t1
  expected_v = out[:, cond_len:].detach().cpu().to(torch.float32).numpy()[0]
  print(f"  PyTorch 1-step DiT forward completed in {pt_elapsed:.2f}s")

  # Deterministic 32-token JSON matching cond_len=32.
  fake_tokens = [151644, 872, 198] + [100 + i for i in range(25)] + [151645, 198, 151644, 77091][:4]
  assert len(fake_tokens) == FULL_NUM_TEXT

  with tempfile.TemporaryDirectory(prefix="ideogram_fullscale_") as tmp:
    work = Path(tmp)
    model_dir = work / "model"
    t_write = time.perf_counter()
    _write_model_dir(
      model_dir,
      tok_dir=tok_dir,
      transformer_cfg_dict=_transformer_config_dict(t_cfg),
      transformer_sd=tr_sd,
      vae_cfg_dict=_vae_config_dict(tiny_vae_params, diffusers_aliases=False),
      vae_sd=dummy_vae_sd,
      text_cfg_dict=_text_encoder_config_dict(tiny_q_cfg, rope_theta=TINY_ROPE_THETA),
      text_sd=dummy_te_sd,
    )
    print(f"  Wrote full-scale safetensors in {time.perf_counter() - t_write:.2f}s")

    llm_path = work / "llm_features.f32"
    z0_path = work / "z0.f32"
    tok_path = work / "tokens.json"
    out_png = work / "out.png"
    dump_dir = work / "dump"
    dump_dir.mkdir(parents=True, exist_ok=True)
    _save_raw_f32(llm_path, llm_cond)
    _save_raw_f32(z0_path, z0)
    tok_path.write_text(json.dumps(fake_tokens))

    zig_elapsed = _run_binary(
      binary,
      [
        "generate",
        "--model", str(model_dir),
        "--prompt", "fullscale",
        "--output", str(out_png),
        "--width", str(FULL_IMG_SIZE),
        "--height", str(FULL_IMG_SIZE),
        "--steps", "1",
        "--mu", "1.25",
        "--std", "2.25",
        "--alpha", "0.25",
        "--seed", "0",
        "--no-snapback",
        "--tokens-file", str(tok_path),
        "--llm-file", str(llm_path),
        "--z0-file", str(z0_path),
        "--dump-dir", str(dump_dir),
      ],
    )
    print(f"  nano-ideogram fullscale completed in {zig_elapsed:.2f}s")

    v_actual = _load_raw(dump_dir / "dit_step0_v.f32", np.dtype("<f4"))
    if v_actual.size == num_image_tokens * TINY_IN_CHANNELS:
      _compare_float(
        res,
        "fullscale.dit_step0_v",
        v_actual.reshape(num_image_tokens, TINY_IN_CHANNELS),
        expected_v,
        DIT_V_TOL,
      )
    else:
      print(
        f"  [FAIL] fullscale.dit_step0_v    unexpected size {v_actual.size} "
        f"(expected {num_image_tokens * TINY_IN_CHANNELS})"
      )
      res.record(False, "fullscale.dit_step0_v")
  return res


def _parse_tokens_json(path: Path) -> list[int]:
  data = json.loads(path.read_text())
  if isinstance(data, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in data):
    return data
  if isinstance(data, dict):
    for key in ("token_ids", "ids", "input_ids"):
      val = data.get(key)
      if isinstance(val, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in val):
        return val
  raise ValueError(f"unrecognized token JSON format in {path}: {type(data).__name__}")


def run_tokenizer_suite(
  binary: Path,
  tok_dir: Path,
) -> SuiteResult:
  print("\n=== Suite: tokenizer (Qwen3-VL-8B-Instruct exact ID parity) ===")
  res = SuiteResult("tokenizer")
  tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))
  tok_json = tok_dir / "tokenizer.json"
  if not tok_json.is_file():
    raise FileNotFoundError(f"tokenizer.json not found at {tok_json}")

  with tempfile.TemporaryDirectory(prefix="ideogram_tok_") as tmp:
    work = Path(tmp)
    for case_name, prompt in TOKENIZER_CASES:
      for add_gen in (False, True):
        text = f"<|im_start|>user\n{prompt}<|im_end|>\n"
        if add_gen:
          text += "<|im_start|>assistant\n"
        expected = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0].tolist()
        out_json = work / f"{case_name}_{int(add_gen)}.json"
        cmd = [
          "tokenize",
          "--tokenizer", str(tok_json),
          "--prompt", prompt,
          "--chat",
          "--out-json", str(out_json),
        ]
        if add_gen:
          cmd.append("--add-gen-prompt")
        _run_binary(binary, cmd)
        actual = _parse_tokens_json(out_json)
        label = f"{case_name}[gen={int(add_gen)}]"
        ok = actual == expected
        if ok:
          print(f"  [PASS] {label:36s} len={len(expected)}")
        else:
          diff_at = next(
            (i for i, (a, e) in enumerate(zip(actual, expected)) if a != e),
            min(len(actual), len(expected)),
          )
          print(
            f"  [FAIL] {label:36s} actual_len={len(actual)} expected_len={len(expected)} "
            f"first_diff@{diff_at}: actual={actual[diff_at:diff_at + 4]} "
            f"expected={expected[diff_at:diff_at + 4]}"
          )
        res.record(ok, label)
  return res


def run_snapback_suite(
  mod: dict[str, Any],
  binary: Path,
) -> SuiteResult:
  print("\n=== Suite: snapback (parity vs ideogram4.snapback.diff_snapback) ===")
  res = SuiteResult("snapback")
  rng = np.random.default_rng(777)
  h, w = 256, 256
  yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
  base = np.stack(
    [
      35.0 + 180.0 * (xx / (w - 1)),
      45.0 + 165.0 * (yy / (h - 1)),
      128.0 + 70.0 * np.sin(xx * 0.06) * np.cos(yy * 0.05),
    ],
    axis=-1,
  )
  ref_arr = np.clip(np.rint(base + rng.normal(0.0, 14.0, (h, w, 3))), 0, 255).astype(np.uint8)
  # Global shade drift + localized high-magnitude edit so both EDT feather and LAB ring run.
  edited_arr = np.clip(ref_arr.astype(np.int16) + np.array([5, -3, 4], dtype=np.int16), 0, 255).astype(
    np.uint8
  )
  edited_arr[64:144, 72:168] = np.array([240, 32, 210], dtype=np.uint8)
  edited_arr[180:210, 40:90] = np.array([25, 225, 45], dtype=np.uint8)

  ref_img = Image.fromarray(ref_arr, mode="RGB")
  out_img = Image.fromarray(edited_arr, mode="RGB")
  expected = np.asarray(mod["diff_snapback"](out_img, ref_img), dtype=np.uint8)

  with tempfile.TemporaryDirectory(prefix="ideogram_snapback_") as tmp:
    work = Path(tmp)
    ref_path = work / "ref.png"
    out_in_path = work / "edited.png"
    out_res_path = work / "snapped.png"
    ref_img.save(ref_path)
    out_img.save(out_in_path)

    elapsed = _run_binary(
      binary,
      [
        "snapback",
        "--output-img", str(out_in_path),
        "--ref-img", str(ref_path),
        "--out", str(out_res_path),
      ],
    )
    print(f"  nano-ideogram snapback completed in {elapsed:.2f}s")
    actual = np.asarray(Image.open(out_res_path).convert("RGB"), dtype=np.uint8)
    _compare_u8_image(res, "snapback.rgb", actual, expected, SNAPBACK_TOL)
  return res


def _parse_args() -> argparse.Namespace:
  p = argparse.ArgumentParser(description="Verify nano-ideogram against ideogram4.6 reference.")
  p.add_argument(
    "--binary",
    type=Path,
    default=Path("./zig-out/bin/nano-ideogram"),
    help="Path to nano-ideogram binary (default: ./zig-out/bin/nano-ideogram)",
  )
  p.add_argument(
    "--ref-repo",
    type=Path,
    default=Path("/tmp/ideogram4.6-ref"),
    help="Path to ideogram4.6 reference repository",
  )
  p.add_argument(
    "--tok-dir",
    type=Path,
    default=Path("/tmp/qwen3-vl-tok"),
    help="Path to Qwen3-VL-8B-Instruct tokenizer directory",
  )
  p.add_argument(
    "--suite",
    choices=("all", "bf16", "diffusers", "fp8", "fullscale", "tokenizer", "snapback"),
    default="all",
    help="Which verification suite to run",
  )
  p.add_argument(
    "--env-m3",
    action="store_true",
    help="Also re-run bf16 suite with NANO_METAL4=0 to verify pure MSL 3.2 path",
  )
  p.add_argument(
    "--device",
    choices=("auto", "cpu", "mps"),
    default="auto",
    help="PyTorch reference device for fullscale suite (tiny suites always use CPU bf16)",
  )
  return p.parse_args()


def main() -> int:
  args = _parse_args()
  binary = args.binary.resolve()
  ref_repo = args.ref_repo.resolve()
  tok_dir = args.tok_dir.resolve()

  if not binary.is_file():
    print(f"ERROR: binary not found: {binary}", file=sys.stderr)
    return 2
  if not os.access(binary, os.X_OK):
    print(f"ERROR: binary is not executable: {binary}", file=sys.stderr)
    return 2
  if not ref_repo.is_dir():
    print(f"ERROR: ref repo not found: {ref_repo}", file=sys.stderr)
    return 2
  if args.suite in ("all", "bf16", "diffusers", "fp8", "fullscale", "tokenizer") and not tok_dir.is_dir():
    print(f"ERROR: tokenizer dir not found: {tok_dir}", file=sys.stderr)
    return 2

  mod = _bootstrap_ideogram4(ref_repo)
  results: list[SuiteResult] = []

  need_tiny_bundle = args.suite in ("all", "bf16", "diffusers", "fp8")
  bundle = (
    _create_tiny_bundle(mod, tok_dir, torch.device("cpu")) if need_tiny_bundle else None
  )

  if args.suite in ("all", "bf16"):
    assert bundle is not None
    results.append(
      run_bf16_suite(
        mod, binary, tok_dir, bundle, run_m3=(args.env_m3 or args.suite == "all")
      )
    )
  if args.suite in ("all", "diffusers"):
    assert bundle is not None
    results.append(run_diffusers_suite(mod, binary, tok_dir, bundle))
  if args.suite in ("all", "fp8"):
    assert bundle is not None
    results.append(run_fp8_suite(mod, binary, tok_dir, bundle))
  if args.suite in ("all", "fullscale"):
    results.append(run_fullscale_suite(mod, binary, tok_dir, device_arg=args.device))
  if args.suite in ("all", "tokenizer"):
    results.append(run_tokenizer_suite(binary, tok_dir))
  if args.suite in ("all", "snapback"):
    results.append(run_snapback_suite(mod, binary))

  print("\n=== Summary ===")
  all_ok = True
  for r in results:
    status = "PASS" if r.ok else "FAIL"
    print(f"  [{status}] {r.name:12s} ({r.checks - len(r.failures)}/{r.checks} checks passed)")
    if not r.ok:
      all_ok = False
      print(f"         failed: {', '.join(r.failures)}")
  return 0 if all_ok else 1


if __name__ == "__main__":
  raise SystemExit(main())
