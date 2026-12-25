#!/usr/bin/env python3
"""Standalone reference verifier for LFM3-VL-2B vision, d1-2B System One, and LFM3-1.7B-DFlash2.

Runs pure MLX/NumPy math against the downloaded official checkpoints under /Users/voiys/models/
to verify numerical parity of nanoattention's Metal/Zig implementation.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image
from tokenizers import Tokenizer


def rms_norm(x: mx.array, w: mx.array, eps: float = 1e-5) -> mx.array:
    xf = x.astype(mx.float32)
    rms = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf * rms * w.astype(mx.float32)).astype(x.dtype)


def layer_norm(x: mx.array, w: mx.array, b: mx.array, eps: float = 1e-6) -> mx.array:
    xf = x.astype(mx.float32)
    mean = mx.mean(xf, axis=-1, keepdims=True)
    var = mx.mean((xf - mean) ** 2, axis=-1, keepdims=True)
    y = (xf - mean) * mx.rsqrt(var + eps)
    return (y * w.astype(mx.float32) + b.astype(mx.float32)).astype(x.dtype)


def silu(x: mx.array) -> mx.array:
    xf = x.astype(mx.float32)
    return (xf * mx.sigmoid(xf)).astype(x.dtype)


def gelu_exact(x: mx.array) -> mx.array:
    xf = x.astype(mx.float32)
    return (0.5 * xf * (1.0 + mx.erf(xf / math.sqrt(2.0)))).astype(x.dtype)


def smart_resize(h: int, w: int, factor: int = 32, min_pixels: int = 65536, max_pixels: int = 16777216) -> tuple[int, int]:
    h_bar = max(factor, round(h / factor) * factor)
    w_bar = max(factor, round(w / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        h_bar = max(factor, math.floor(h / beta / factor) * factor)
        w_bar = max(factor, math.floor(w / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        h_bar = math.ceil(h * beta / factor) * factor
        w_bar = math.ceil(w * beta / factor) * factor
    return h_bar, w_bar


def preprocess_image(img_path: str, max_image_tokens: int = 1024, max_pixels_cap: int = 16777216):
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    max_p = min(max_pixels_cap, max_image_tokens * 32 * 32) if max_image_tokens > 0 else max_pixels_cap
    min_p = min(65536, max_p)
    rh, rw = smart_resize(h, w, factor=32, min_pixels=min_p, max_pixels=max_p)
    if (rw, rh) != (w, h):
        img = img.resize((rw, rh), Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5  # [rh, rw, 3]
    arr = arr.transpose(2, 0, 1)  # [3, rh, rw]
    gh, gw = rh // 16, rw // 16
    m = 2
    p = arr.reshape(3, gh // m, m, 16, gw // m, m, 16)
    p = p.transpose(1, 4, 2, 5, 0, 3, 6)  # [gh/2, gw/2, 2, 2, 3, 16, 16]
    p = np.repeat(p[:, :, :, :, :, None, :, :], 2, axis=5)  # T=2 duplicate
    patches = p.reshape(gh * gw, 3 * 2 * 16 * 16)
    return mx.array(patches), gh, gw


def run_vision_ref(model_dir: str, img_path: str, max_image_tokens: int = 1024) -> np.ndarray:
    cfg = json.loads(Path(model_dir, "config.json").read_text())
    vc = cfg["vision_config"]
    weights = mx.load(str(Path(model_dir, "model.safetensors")))
    max_p = cfg.get("d1_vision_max_pixels", 16777216)
    patches, gh, gw = preprocess_image(img_path, max_image_tokens=max_image_tokens, max_pixels_cap=max_p)
    dtype = mx.float32
    x = patches.astype(dtype)
    x = x @ weights["vision_tower.patchifier.weight"].astype(dtype).T
    x = rms_norm(x, weights["vision_tower.embedding_norm.weight"].astype(dtype), vc["norm_eps"])

    m = vc["spatial_merge_size"]
    n_tok = gh * gw
    idx = np.arange(n_tok)
    blk = idx // (m * m)
    rem = idx % (m * m)
    h_pos = (blk // (gw // m)) * m + (rem // m)
    w_pos = (blk % (gw // m)) * m + (rem % m)
    hd = vc["hidden_size"] // vc["num_attention_heads"]
    sdim = hd // 2
    theta = vc["rope_parameters"]["rope_theta"]
    inv_freq = 1.0 / (theta ** (np.arange(0, sdim, 2, dtype=np.float32) / sdim))
    fh = h_pos[:, None].astype(np.float32) * inv_freq[None, :]
    fw = w_pos[:, None].astype(np.float32) * inv_freq[None, :]
    fhw = np.concatenate([fh, fw], axis=-1)
    ang = np.concatenate([fhw, fhw], axis=-1)
    cos = mx.array(np.cos(ang), dtype=dtype)[:, None, :]
    sin = mx.array(np.sin(ang), dtype=dtype)[:, None, :]

    def rot_half(t):
        h2 = t.shape[-1] // 2
        return mx.concatenate([-t[..., h2:], t[..., :h2]], axis=-1)

    hq = vc["num_attention_heads"]
    hkv = vc["num_key_value_heads"]
    rep = hq // hkv

    for li, lt in enumerate(vc["layer_types"]):
        pfx = f"vision_tower.layers.{li}."
        n = rms_norm(x, weights[pfx + "operator_norm.weight"].astype(dtype), vc["norm_eps"])
        if lt == "conv":
            bcx = n @ weights[pfx + "conv.in_proj.weight"].astype(dtype).T
            B, C, X = mx.split(bcx, 3, axis=-1)
            gated = B * X
            g4 = gated.reshape(gh // m, gw // m, m, m, -1).transpose(0, 2, 1, 3, 4).reshape(1, gh, gw, -1)
            cw = weights[pfx + "conv.spatial_conv.weight"].astype(dtype)
            if cw.shape[1] == 1 and cw.shape[2] == 3:
                cw = cw.transpose(0, 2, 3, 1)
            conv_out = mx.conv2d(g4, cw, padding=1, groups=vc["hidden_size"])
            conv_out = conv_out.reshape(gh // m, m, gw // m, m, -1).transpose(0, 2, 1, 3, 4).reshape(n_tok, -1)
            op_out = (C * conv_out) @ weights[pfx + "conv.out_proj.weight"].astype(dtype).T
        else:
            q = (n @ weights[pfx + "self_attn.q_proj.weight"].astype(dtype).T).reshape(n_tok, hq, hd)
            k = (n @ weights[pfx + "self_attn.k_proj.weight"].astype(dtype).T).reshape(n_tok, hkv, hd)
            v = (n @ weights[pfx + "self_attn.v_proj.weight"].astype(dtype).T).reshape(n_tok, hkv, hd)
            q = rms_norm(q, weights[pfx + "self_attn.q_layernorm.weight"].astype(dtype), vc["norm_eps"])
            k = rms_norm(k, weights[pfx + "self_attn.k_layernorm.weight"].astype(dtype), vc["norm_eps"])
            q = q * cos + rot_half(q) * sin
            k = k * cos + rot_half(k) * sin
            q4 = q.transpose(1, 0, 2)[None]
            k4 = mx.repeat(k.transpose(1, 0, 2), rep, axis=0)[None]
            v4 = mx.repeat(v.transpose(1, 0, 2), rep, axis=0)[None]
            att = mx.fast.scaled_dot_product_attention(q4, k4, v4, scale=hd**-0.5)[0].transpose(1, 0, 2).reshape(n_tok, -1)
            op_out = att @ weights[pfx + "self_attn.out_proj.weight"].astype(dtype).T
        x = x + op_out
        fn = rms_norm(x, weights[pfx + "ffn_norm.weight"].astype(dtype), vc["norm_eps"])
        w1 = fn @ weights[pfx + "feed_forward.w1.weight"].astype(dtype).T
        w3 = fn @ weights[pfx + "feed_forward.w3.weight"].astype(dtype).T
        x = x + (silu(w1) * w3) @ weights[pfx + "feed_forward.w2.weight"].astype(dtype).T

    ln = layer_norm(
        x,
        weights["multi_modal_projector.layer_norm.weight"].astype(dtype),
        weights["multi_modal_projector.layer_norm.bias"].astype(dtype),
        cfg["projector_layer_norm_eps"],
    )
    merged = ln.reshape(n_tok // (m * m), -1)
    h1 = merged @ weights["multi_modal_projector.linear_1.weight"].astype(dtype).T + weights["multi_modal_projector.linear_1.bias"].astype(dtype)
    out = gelu_exact(h1) @ weights["multi_modal_projector.linear_2.weight"].astype(dtype).T + weights["multi_modal_projector.linear_2.bias"].astype(dtype)
    mx.eval(out)
    return np.asarray(out, dtype=np.float32)


def dequant_linear(x: mx.array, weights: dict, pfx: str) -> mx.array:
    w = weights[pfx + ".weight"]
    if pfx + ".scales" in weights:
        s = weights[pfx + ".scales"]
        b = weights[pfx + ".biases"]
        in_dim = x.shape[-1]
        gs = in_dim // s.shape[-1]
        bits = (w.shape[-1] * 32) // in_dim
        return mx.quantized_matmul(x, w, s, b, transpose=True, group_size=gs, bits=bits)
    return x @ w.astype(x.dtype).T


def dequant_embed(ids: mx.array, weights: dict, pfx: str, hidden_size: int) -> mx.array:
    w = weights[pfx + ".weight"]
    if pfx + ".scales" in weights:
        s = weights[pfx + ".scales"]
        b = weights[pfx + ".biases"]
        gs = hidden_size // s.shape[-1]
        bits = (w.shape[-1] * 32) // hidden_size
        return mx.dequantize(w[ids], s[ids], b[ids], group_size=gs, bits=bits).astype(mx.float32)
    return w[ids].astype(mx.float32)


def run_lfm3_backbone(
    model_dir: str,
    ids: list[int],
    state_len: int | None,
    question_ids: list[int] | None,
    image_feats: np.ndarray | None = None,
):
    cfg = json.loads(Path(model_dir, "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    weights = mx.load(str(Path(model_dir, "model.safetensors")))
    pfx_m = "language_model.model." if "language_model.model.embed_tokens.weight" in weights else "model."

    T = len(ids)
    H = tc["hidden_size"]
    hq = tc["num_attention_heads"]
    hkv = tc["num_key_value_heads"]
    hd = tc["head_dim"]
    rep = hq // hkv
    eps = tc["norm_eps"]
    win = tc["sliding_window"]

    x = dequant_embed(mx.array(ids, dtype=mx.int32), weights, pfx_m + "embed_tokens", H)
    if image_feats is not None:
        img_id = cfg["image_token_id"]
        x_np = np.asarray(x, dtype=np.float32).copy()
        img_pos = [i for i, t in enumerate(ids) if t == img_id]
        assert len(img_pos) == image_feats.shape[0], f"img tokens {len(img_pos)} != feats {image_feats.shape[0]}"
        x_np[img_pos] = image_feats
        x = mx.array(x_np, dtype=mx.float32)

    def make_rope(theta, partial):
        half = hd // 2
        angles = min(half, int(math.floor(partial * hd)) // 2)
        inv = np.zeros(half, dtype=np.float32)
        for i in range(angles):
            inv[i] = 1.0 / float(theta ** np.float32(2 * i / hd))
        pos = np.arange(T, dtype=np.float32)[:, None]
        ang = pos * inv[None, :]
        c = np.concatenate([np.cos(ang), np.cos(ang)], axis=-1)
        s = np.concatenate([np.sin(ang), np.sin(ang)], axis=-1)
        return mx.array(c)[:, None, :], mx.array(s)[:, None, :]

    rp = tc["rope_parameters"]
    cos_f, sin_f = make_rope(rp["full_attention"]["rope_theta"], rp["full_attention"].get("partial_rotary_factor", 1.0))
    cos_s, sin_s = make_rope(rp["sliding_attention"]["rope_theta"], rp["sliding_attention"].get("partial_rotary_factor", 1.0))

    def rot_half(t):
        h2 = t.shape[-1] // 2
        return mx.concatenate([-t[..., h2:], t[..., :h2]], axis=-1)

    q_idx = np.arange(T)[:, None]
    k_idx = np.arange(T)[None, :]
    sliding_allow = (k_idx <= q_idx) & (k_idx > q_idx - win)
    if state_len is None:
        full_allow = k_idx <= q_idx
    elif question_ids is None:
        full_allow = (k_idx <= q_idx) | ((q_idx < state_len) & (k_idx < state_len))
    else:
        g = np.asarray(question_ids, dtype=np.int32)
        full_allow = (q_idx < state_len) | (k_idx < state_len) | (g[:, None] == g[None, :])
    full_mask = mx.array(np.where(full_allow, 0.0, -1e9), dtype=mx.float32)[None, None]
    sliding_mask = mx.array(np.where(sliding_allow, 0.0, -1e9), dtype=mx.float32)[None, None]

    traces = [np.asarray(x, dtype=np.float32)]
    for li, lt in enumerate(tc["layer_types"]):
        lp = f"{pfx_m}layers.{li}."
        n = rms_norm(x, weights[lp + "operator_norm.weight"].astype(mx.float32), eps)
        if lt == "conv":
            bcx = dequant_linear(n, weights, lp + "conv.in_proj")
            B, C, X = mx.split(bcx, 3, axis=-1)
            u = B * X
            cw = weights[lp + "conv.conv.weight"].astype(mx.float32)
            taps = cw.shape[1]
            u_pad = mx.concatenate([mx.zeros((taps - 1, H), dtype=mx.float32), u], axis=0)
            v = mx.zeros((T, H), dtype=mx.float32)
            for k in range(taps):
                v = v + u_pad[k : k + T] * cw[:, k, 0][None, :]
            op_out = dequant_linear(C * v, weights, lp + "conv.out_proj")
        else:
            q = dequant_linear(n, weights, lp + "self_attn.q_proj").reshape(T, hq, hd)
            k = dequant_linear(n, weights, lp + "self_attn.k_proj").reshape(T, hkv, hd)
            v = dequant_linear(n, weights, lp + "self_attn.v_proj").reshape(T, hkv, hd)
            gate = mx.sigmoid(dequant_linear(n, weights, lp + "self_attn.gate_proj"))
            q = rms_norm(q, weights[lp + "self_attn.q_norm.weight"].astype(mx.float32), eps)
            k = rms_norm(k, weights[lp + "self_attn.k_norm.weight"].astype(mx.float32), eps)
            cs, sn = (cos_f, sin_f) if lt == "full_attention" else (cos_s, sin_s)
            q = q * cs + rot_half(q) * sn
            k = k * cs + rot_half(k) * sn
            q4 = q.transpose(1, 0, 2)[None]
            k4 = mx.repeat(k.transpose(1, 0, 2), rep, axis=0)[None]
            v4 = mx.repeat(v.transpose(1, 0, 2), rep, axis=0)[None]
            mask = full_mask if lt == "full_attention" else sliding_mask
            att = mx.fast.scaled_dot_product_attention(q4, k4, v4, scale=hd**-0.5, mask=mask)[0].transpose(1, 0, 2)
            att = (att * gate[:, :, None]).reshape(T, -1)
            op_out = dequant_linear(att, weights, lp + "self_attn.o_proj")
        x = x + rms_norm(op_out, weights[lp + "post_operator_norm.weight"].astype(mx.float32), eps)
        fn = rms_norm(x, weights[lp + "ffn_norm.weight"].astype(mx.float32), eps)
        w1 = dequant_linear(fn, weights, lp + "feed_forward.w1")
        w3 = dequant_linear(fn, weights, lp + "feed_forward.w3")
        f = dequant_linear(silu(w1) * w3, weights, lp + "feed_forward.w2")
        x = x + rms_norm(f, weights[lp + "post_ffn_norm.weight"].astype(mx.float32), eps)
        mx.eval(x)
        traces.append(np.asarray(x, dtype=np.float32))

    norm_h = rms_norm(x, weights[pfx_m + "embedding_norm.weight"].astype(mx.float32), eps)
    mx.eval(norm_h)
    return np.asarray(norm_h, dtype=np.float32), traces, weights, pfx_m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["vision", "d1-check", "dflash2-check"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", default=None)
    ap.add_argument("--image", default="/tmp/lfm3_goldens/test.png")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.cmd == "vision":
        feats = run_vision_ref(args.model, args.image)
        print(f"vision feats shape={feats.shape} min={feats.min():.4f} max={feats.max():.4f} mean={feats.mean():.4f} std={feats.std():.4f}")
        print("first 8 values of token 0:", np.round(feats[0, :8], 5).tolist())
        if args.out:
            np.save(args.out, feats)

    elif args.cmd == "d1-check":
        tok = Tokenizer.from_file(str(Path(args.model, "tokenizer.json")))
        cal = json.loads(Path(args.model, "calibration.json").read_text())
        print("loaded calibration.json: default temp =", cal["default"], "tables =", sorted(cal["tables"].keys()))
        state = "Invoice #4821 from Acme Corp dated 2026-11-15 for $1,250.00. Customer requested a full refund due to damaged goods."
        prompt = f"<|startoftext|><|im_start|>user\n{state}\n\nQuestion: Is this a refund request?\nA. Yes\nB. No<|im_end|>\n<|im_start|>assistant\n<think></think>"
        ids = tok.encode(prompt, add_special_tokens=False).ids
        norm_h, _, weights, pfx_m = run_lfm3_backbone(args.model, ids, state_len=len(ids), question_ids=None)
        logits = np.asarray(dequant_linear(mx.array(norm_h[-1:]), weights, pfx_m + "embed_tokens")[0], dtype=np.float32)
        top5 = np.argsort(logits)[-5:][::-1]
        print("top5 tokens:", [(int(t), tok.decode([int(t)]), round(float(logits[t]), 3)) for t in top5])

    elif args.cmd == "dflash2-check":
        tok = Tokenizer.from_file(str(Path(args.model, "tokenizer.json")))
        dcfg = json.loads(Path(args.draft, "config.json").read_text())
        prompt = "<|startoftext|><|im_start|>user\nWhat is the capital of France? Answer in one short sentence.<|im_end|>\n<|im_start|>assistant\n<think></think>"
        ids = tok.encode(prompt, add_special_tokens=False).ids
        norm_h, traces, weights, pfx_m = run_lfm3_backbone(args.model, ids, state_len=None, question_ids=None)
        H = norm_h.shape[-1]
        logits = np.asarray(dequant_linear(mx.array(norm_h[-1:]), weights, pfx_m + "embed_tokens")[0], dtype=np.float32)
        anchor = int(np.argmax(logits))
        print(f"prompt len={len(ids)}, anchor={anchor} ({tok.decode([anchor])!r}), traces={len(traces)}")

        dw = mx.load(str(Path(args.draft, "model.safetensors")))
        tids = dcfg["target_layer_ids"]
        B = dcfg["block_size"]
        blk_ids = [anchor] + [124893] * (B - 1)
        h0 = dequant_embed(mx.array(blk_ids, dtype=mx.int32), weights, pfx_m + "embed_tokens", H)
        T = len(ids)
        hq, hkv, hd = dcfg["num_attention_heads"], dcfg["num_key_value_heads"], dcfg["head_dim"]
        rep = hq // hkv
        theta = dcfg["rope_theta"]
        inv = 1.0 / (theta ** (np.arange(0, hd, 2, dtype=np.float32) / hd))

        def apply_rope_il(t, pos0):
            L = t.shape[0]
            pos = (pos0 + np.arange(L, dtype=np.float32))[:, None]
            ang = pos * inv[None, :]
            c = mx.array(np.cos(ang))[:, None, :]
            s = mx.array(np.sin(ang))[:, None, :]
            x0 = t[..., 0::2]
            x1 = t[..., 1::2]
            y0 = x0 * c - x1 * s
            y1 = x0 * s + x1 * c
            return mx.stack([y0, y1], axis=-1).reshape(t.shape)

        def dyn_conv(x_in, coef, base_k, stage, res=None):
            # Matches lfm.mm & dflash2.metal df_grouped_dyn_conv:
            # coef is [L, 2, taps, G] computed ONCE from the layer's normed input x!
            L, HH = x_in.shape
            gs = dcfg["conv_group_size"]
            taps = dcfg["conv_kernel_size"]
            out = mx.zeros_like(x_in) if res is None else res
            for off in range(taps):
                bw = base_k[stage, off][None, :]
                dw = mx.repeat(coef[:, stage, off, :], gs, axis=-1)
                shifted = x_in if off == 0 else mx.concatenate([mx.zeros((off, HH), dtype=mx.float32), x_in[:-off]], axis=0)
                out = out + (bw + dw) * shifted
            return out

        for label, offset in [("post-layer trace[tid+1]", 1), ("pre-layer trace[tid]", 0)]:
            cat = np.concatenate([traces[tid + offset] for tid in tids], axis=-1)
            ctx_h = rms_norm(mx.array(cat, dtype=mx.float32) @ dw["fc.weight"].astype(mx.float32).T, dw["hidden_norm.weight"].astype(mx.float32), dcfg["norm_eps"])
            h = h0
            gs = dcfg["conv_group_size"]
            G = H // gs
            taps = dcfg["conv_kernel_size"]
            for l in range(dcfg["num_hidden_layers"]):
                lp = f"layers.{l}."
                n = rms_norm(h, dw[lp + "input_layernorm.weight"].astype(mx.float32), dcfg["norm_eps"])
                ab = dw[lp + "attention_conv.base_kernel"].astype(mx.float32)
                ap = dw[lp + "attention_conv.kernel_projection.weight"].astype(mx.float32)
                a_coef = (n @ ap.T).reshape(B, 2, taps, G)
                n_c = dyn_conv(n, a_coef, ab, 0)
                q = (n_c @ dw[lp + "self_attn.q_proj.weight"].astype(mx.float32).T).reshape(B, hq, hd)
                k_ctx = (ctx_h @ dw[lp + "self_attn.k_proj.weight"].astype(mx.float32).T).reshape(T, hkv, hd)
                v_ctx = (ctx_h @ dw[lp + "self_attn.v_proj.weight"].astype(mx.float32).T).reshape(T, hkv, hd)
                k_blk = (n_c @ dw[lp + "self_attn.k_proj.weight"].astype(mx.float32).T).reshape(B, hkv, hd)
                v_blk = (n_c @ dw[lp + "self_attn.v_proj.weight"].astype(mx.float32).T).reshape(B, hkv, hd)
                qn = dw[lp + "self_attn.q_layernorm.weight"].astype(mx.float32)
                kn = dw[lp + "self_attn.k_layernorm.weight"].astype(mx.float32)
                q = apply_rope_il(rms_norm(q, qn, dcfg["norm_eps"]), T)
                k_ctx = apply_rope_il(rms_norm(k_ctx, kn, dcfg["norm_eps"]), 0)
                k_blk = apply_rope_il(rms_norm(k_blk, kn, dcfg["norm_eps"]), T)
                k_all = mx.concatenate([k_ctx, k_blk], axis=0)
                v_all = mx.concatenate([v_ctx, v_blk], axis=0)
                att = mx.fast.scaled_dot_product_attention(
                    q.transpose(1, 0, 2)[None],
                    mx.repeat(k_all.transpose(1, 0, 2), rep, axis=0)[None],
                    mx.repeat(v_all.transpose(1, 0, 2), rep, axis=0)[None],
                    scale=hd**-0.5,
                )[0].transpose(1, 0, 2).reshape(B, -1)
                att_out = att @ dw[lp + "self_attn.out_proj.weight"].astype(mx.float32).T
                h = dyn_conv(att_out, a_coef, ab, 1, res=h)
                fn = rms_norm(h, dw[lp + "post_attention_layernorm.weight"].astype(mx.float32), dcfg["norm_eps"])
                mb = dw[lp + "mlp_conv.base_kernel"].astype(mx.float32)
                mp = dw[lp + "mlp_conv.kernel_projection.weight"].astype(mx.float32)
                m_coef = (fn @ mp.T).reshape(B, 2, taps, G)
                fn_c = dyn_conv(fn, m_coef, mb, 0)
                w1 = fn_c @ dw[lp + "mlp.w1.weight"].astype(mx.float32).T
                w3 = fn_c @ dw[lp + "mlp.w3.weight"].astype(mx.float32).T
                ffn = (silu(w1) * w3) @ dw[lp + "mlp.w2.weight"].astype(mx.float32).T
                h = dyn_conv(ffn, m_coef, mb, 1, res=h)
            nh = rms_norm(h, dw["norm.weight"].astype(mx.float32), dcfg["norm_eps"])
            dlogits = np.asarray(dequant_linear(nh[1:7], weights, pfx_m + "embed_tokens"), dtype=np.float32)
            preds = [int(np.argmax(dlogits[i])) for i in range(6)]
            print(f"[{label}] draft pos 1..6 preds:", [(p, tok.decode([p])) for p in preds])


if __name__ == "__main__":
    main()
