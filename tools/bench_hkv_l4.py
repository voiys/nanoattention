#!/usr/bin/env python3
"""
Non-Gameable Benchmark Suite for HorizonKV-style NVMe L4 Virtual Attention,
Persistent NANOHKV1 Cartridges, and CLS SPILL-to-L4 in `nanoattention`.

Zero external ML dependencies (pure Python stdlib + `nano cls eval` binary).
Uses real non-repeating repository source files (never synthetic wallpaper)
interleaved with incompressible PRNG `(entity, 7-digit passkey)` records.

Suites:
  1. Anti-saturation (N in {10, 50, 200, 500}) at L=32K/64K:
     full-kv vs sink-recent vs cls-zero-ttt vs hkv-l4 (prefill_l4=1 vs 0) vs cls+spill-l4
  2. Scaling & Caveat #1 latency + O(1) memory proof across L in {16K, 32K, 64K, 128K}
  3. Caveat #3 Persistent NANOHKV1 save + cold-start reload parity & speedup
"""
import argparse
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path


def collect_repo_corpus(repo_root: Path) -> list[tuple[str, str]]:
    """Collect real non-repeating source/doc files for high-entropy filler."""
    files: list[tuple[str, str]] = []
    for sub in ("src", "docs", "proofs", "tools"):
        base = repo_root / sub
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix not in (".zig", ".metal", ".md", ".lean", ".py", ".m", ".c", ".h", ".fire"):
                continue
            if p.name.startswith("bench_") or p.name.endswith("_m4.metal"):
                continue
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if len(txt) < 256:
                continue
            files.append((str(p.relative_to(repo_root)), txt))
    return files


def build_incompressible_context(
    corpus: list[tuple[str, str]],
    target_chars: int,
    num_facts: int,
    seed: int,
) -> tuple[str, list[dict], dict]:
    """
    Build a high-entropy context (~target_chars) from real repo files with
    `num_facts` uniformly distributed incompressible (entity, 7-digit passkey) records.
    """
    rng = random.Random(seed)
    order = list(range(len(corpus)))
    rng.shuffle(order)

    # Assemble real non-repeating text pool (if target_chars exceeds total unique corpus,
    # salt chunks with unique UUID-like session headers and record repeated_files honestly).
    chunks: list[str] = []
    total_len = 0
    repeated_files = 0
    pass_idx = 0
    while total_len < target_chars:
        for idx in order:
            rel, txt = corpus[idx]
            if pass_idx > 0:
                repeated_files += 1
                header = f"\n// --- archive-pass-{pass_idx} file={rel} salt={rng.getrandbits(64):016x} ---\n"
            else:
                header = f"\n// --- file={rel} ---\n"
            piece = header + txt + "\n"
            chunks.append(piece)
            total_len += len(piece)
            if total_len >= target_chars:
                break
        pass_idx += 1

    base_text = "".join(chunks)[:target_chars]
    # Split into `num_facts + 1` slices and insert one unique fact at each boundary (from 3% to 92%).
    prefixes = [
        "ORION", "ZEPHYR", "KESTREL", "COBALT", "VESPER", "HELIOS", "LYNX", "TITAN",
        "QUARTZ", "SOLARIS", "AETHER", "VALKYR", "DRACO", "CIPHER", "NOVA", "PYRO",
    ]
    facts: list[dict] = []
    used_codes: set[str] = set()
    used_keys: set[str] = set()
    for i in range(num_facts):
        while True:
            ent = f"{prefixes[i % len(prefixes)]}-{rng.randint(1000, 9999)}-{chr(65 + (i % 26))}{chr(65 + ((i // 26) % 26))}"
            if ent not in used_codes:
                used_codes.add(ent)
                break
        while True:
            pk = f"{rng.randint(1000000, 9999999)}"
            if pk not in used_keys:
                used_keys.add(pk)
                break
        fact_line = f"\n[FACT #{i+1:04d}] Vault entity {ent} has secret passkey {pk}.\n"
        facts.append({"idx": i, "entity": ent, "passkey": pk, "line": fact_line})

    out_parts: list[str] = []
    n_len = len(base_text)
    prev = 0
    for i, f in enumerate(facts):
        frac = 0.03 + 0.89 * (i / max(1, num_facts - 1)) if num_facts > 1 else 0.10
        pos = int(n_len * frac)
        # Snap to nearest newline so we never split mid-identifier.
        nl = base_text.find("\n", pos)
        if nl != -1 and nl < n_len - 10:
            pos = nl + 1
        if pos < prev:
            pos = prev
        out_parts.append(base_text[prev:pos])
        out_parts.append(f["line"])
        f["char_pos"] = sum(len(p) for p in out_parts) - len(f["line"])
        prev = pos
    out_parts.append(base_text[prev:])
    full_text = "".join(out_parts)

    raw_bytes = full_text.encode("utf-8")
    comp = zlib.compress(raw_bytes, level=6)
    zlib_bpb = (len(comp) * 8.0) / max(1, len(raw_bytes))
    receipt = {
        "chars": len(full_text),
        "bytes": len(raw_bytes),
        "zlib_bpb": round(zlib_bpb, 3),
        "repeated_files": repeated_files,
        "num_facts": num_facts,
    }
    return full_text, facts, receipt


def select_eval_queries(facts: list[dict], max_queries: int) -> list[dict]:
    if len(facts) <= max_queries:
        chosen = facts
    else:
        step = (len(facts) - 1) / max(1, max_queries - 1)
        idxs = sorted({round(i * step) for i in range(max_queries)})
        chosen = [facts[i] for i in idxs]
    queries = []
    for f in chosen:
        queries.append({
            "id": f"fact_{f['idx']:04d}",
            "entity": f["entity"],
            "expected": f["passkey"],
            "query": f"Question: What is the exact 7-digit secret passkey for vault entity {f['entity']}?\nAnswer: The secret passkey for vault entity {f['entity']} is ",
            "query_symbols": [f["entity"]],
            "max_tokens": 16,
        })
    return queries


def read_f32_logits(path: Path) -> list[float]:
    data = path.read_bytes()
    n = len(data) // 4
    return list(struct.unpack(f"<{n}f", data[: n * 4]))


def kl_and_top1(ref_logits: list[float], cand_logits: list[float], n_queries: int) -> tuple[float, float]:
    assert len(ref_logits) == len(cand_logits) and len(ref_logits) > 0
    assert len(ref_logits) % n_queries == 0, f"logits length {len(ref_logits)} not divisible by {n_queries}"
    assert all(math.isfinite(x) for x in ref_logits), "non-finite ref_logits detected"
    assert all(math.isfinite(x) for x in cand_logits), "non-finite cand_logits detected"
    vocab = len(ref_logits) // n_queries
    kls = []
    top1_hits = 0
    for q in range(n_queries):
        a = ref_logits[q * vocab : (q + 1) * vocab]
        b = cand_logits[q * vocab : (q + 1) * vocab]
        ma = max(a)
        mb = max(b)
        top_a = a.index(ma)
        top_b = b.index(mb)
        if top_a == top_b:
            top1_hits += 1
        ea = [math.exp(x - ma) for x in a]
        eb = [math.exp(x - mb) for x in b]
        sa = math.fsum(ea)
        sb = math.fsum(eb)
        log_sa = math.log(sa)
        log_sb = math.log(sb)
        kl = 0.0
        for x, y, ex in zip(a, b, ea):
            p = ex / sa
            if p > 1e-12:
                lp = (x - ma) - log_sa
                lq = (y - mb) - log_sb
                kl += p * (lp - lq)
        kls.append(max(0.0, kl))
    return sum(kls) / len(kls), top1_hits / n_queries


def run_nano_eval(
    nano_bin: Path,
    model_dir: Path,
    mode: str,
    context_file: Path | None,
    queries_jsonl: Path,
    extra_args: list[str],
    dump_logits: Path | None = None,
) -> tuple[list[dict], float]:
    cmd = [
        str(nano_bin),
        "cls",
        "eval",
        str(model_dir),
        "--mode",
        mode,
        "--queries-jsonl",
        str(queries_jsonl),
        "--warmup",
        "1",
    ]
    if context_file is not None:
        cmd += ["--context-file", str(context_file)]
    if dump_logits is not None:
        cmd += ["--dump-logits", str(dump_logits)]
    cmd += extra_args

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        print(f"COMMAND FAILED ({proc.returncode}): {' '.join(cmd)}", file=sys.stderr)
        print("STDERR:\n" + proc.stderr, file=sys.stderr)
        print("STDOUT:\n" + proc.stdout, file=sys.stderr)
        raise RuntimeError(f"nano cls eval failed for mode={mode}")

    rows = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        rows.append(json.loads(line))
    return rows, wall_s


def summarize_run(rows: list[dict], queries: list[dict], wall_s: float) -> dict:
    assert len(rows) == len(queries), f"row count mismatch {len(rows)} != {len(queries)}"
    hits = 0
    for r, q in zip(rows, queries):
        if q["expected"] in r["gen_text"]:
            hits += 1
    first = rows[0]
    q_prefill_ms = [r["query_prefill_ms"] for r in rows]
    q_box_ms = [r.get("query_l4_box_ms", 0.0) for r in rows]
    q_nvme_ms = [r.get("query_l4_nvme_ms", 0.0) for r in rows]
    dec_tps = [r["decode_tok_s"] for r in rows if r["decode_tok_s"] > 0]
    rbs = [r["rollback_us"] for r in rows[1:]]
    escalated = sum(1 for r in rows if r.get("escalated"))
    spill_l4 = sum(1 for r in rows if r.get("spill_handled_by_l4"))
    return {
        "mode": first["mode"],
        "context_tokens": first["context_tokens"],
        "hits": hits,
        "total": len(queries),
        "acc": round(hits / max(1, len(queries)), 4),
        "escalated": escalated,
        "spill_handled_by_l4": spill_l4,
        "prefill_ms": round(first["prefill_ms"], 2),
        "prefill_tok_s": round(first["prefill_tok_s"], 1),
        "materialize_ms": round(sum(r["materialize_ms"] for r in rows), 2),
        "hkv_save_ms": round(sum(r.get("hkv_save_ms", 0.0) for r in rows), 2),
        "hkv_load_ms": round(sum(r.get("hkv_load_ms", 0.0) for r in rows), 2),
        "mean_query_ms": round(sum(q_prefill_ms) / len(q_prefill_ms), 2),
        "mean_l4_box_ms": round(sum(q_box_ms) / len(q_box_ms), 2),
        "mean_l4_nvme_ms": round(sum(q_nvme_ms) / len(q_nvme_ms), 2),
        "mean_decode_tok_s": round(sum(dec_tps) / max(1, len(dec_tps)), 1),
        "mean_rollback_us": round(sum(rbs) / max(1, len(rbs)), 1) if rbs else 0.0,
        "warm_live_mib": round(max(r["warm_live_bytes"] for r in rows) / (1024 * 1024), 2),
        "hkv_gpu_mib": round(max(r.get("hkv_gpu_bytes", 0) for r in rows) / (1024 * 1024), 2),
        "hkv_nvme_mib": round(max(r.get("hkv_nvme_bytes", 0) for r in rows) / (1024 * 1024), 2),
        "hkv_host_mib": round(max(r.get("hkv_host_bytes", 0) for r in rows) / (1024 * 1024), 4),
        "metal_idle_mib": round(first["metal_idle_bytes"] / (1024 * 1024), 1),
        "metal_peak_mib": round(max(r["metal_prefill_peak_bytes"] for r in rows) / (1024 * 1024), 1),
        "metal_post_q_mib": round(max(r["metal_post_query_bytes"] for r in rows) / (1024 * 1024), 1),
        "phys_footprint_mib": round(max(r["phys_footprint_bytes"] for r in rows) / (1024 * 1024), 1),
        "hkv_n_blocks": max(r.get("hkv_n_blocks", 0) for r in rows),
        "hkv_evict_gpu_ms": round(max(r.get("hkv_evict_gpu_ms", 0.0) for r in rows), 2),
        "hkv_evict_io_ms": round(max(r.get("hkv_evict_io_ms", 0.0) for r in rows), 2),
        "wall_s": round(wall_s, 2),
    }


def dir_size_bytes(d: Path) -> int:
    total = 0
    for p in d.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nano", type=Path, default=Path("zig-out/bin/nano"))
    ap.add_argument("--model", type=Path, default=Path.home() / "models/LFM3-1.7B-MLX-4bit")
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--out-json", type=Path, default=Path("/tmp/bench_hkv_l4_results.json"))
    ap.add_argument("--queries", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--skip-128k", action="store_true")
    args = ap.parse_args()

    corpus = collect_repo_corpus(args.repo)
    assert len(corpus) >= 10, f"expected repo corpus files, found {len(corpus)}"

    results = {
        "model": str(args.model),
        "anti_saturation": [],
        "scaling": [],
        "cartridge_resume": {},
    }

    with tempfile.TemporaryDirectory(prefix="bench_hkv_l4_") as td:
        tmp = Path(td)

        # =====================================================================
        # SUITE 1: Anti-Saturation (N in {10, 50, 200, 500}) at ~32K tokens
        # (~125,000 chars ~ 32K tokens on LFM3 BPE)
        # =====================================================================
        print("\n=== SUITE 1: Anti-Saturation Stress Test (L ~ 32K tokens) ===", flush=True)
        for n_facts in (10, 50, 200, 500):
            text, facts, receipt = build_incompressible_context(corpus, 125_000, n_facts, args.seed + n_facts)
            assert receipt["zlib_bpb"] >= 1.2, f"wallpaper detected: {receipt}"
            ctx_path = tmp / f"ctx_n{n_facts}.txt"
            ctx_path.write_text(text, encoding="utf-8")

            queries = select_eval_queries(facts, min(args.queries, n_facts))
            q_path = tmp / f"queries_n{n_facts}.jsonl"
            with q_path.open("w", encoding="utf-8") as f:
                for q in queries:
                    f.write(json.dumps({
                        "id": q["id"],
                        "query": q["query"],
                        "query_symbols": q["query_symbols"],
                        "max_tokens": q["max_tokens"],
                    }) + "\n")

            entry = {"n_facts": n_facts, "corpus": receipt, "modes": {}}
            ref_logits_path = tmp / f"logits_full_n{n_facts}.bin"

            mode_specs = [
                ("full-kv", "full-kv", [], ref_logits_path),
                ("sink-recent", "sink-recent", [], None),
                ("cls-zero-ttt", "cls-zero-ttt", [], None),
                ("hkv-l4-prefill1", "hkv-l4", ["--hkv-prefill-l4", "1", "--hkv-hot", "512", "--hkv-top-blocks", "48", "--hkv-max-paged", "512"], tmp / f"logits_hkv1_n{n_facts}.bin"),
                ("hkv-l4-prefill0", "hkv-l4", ["--hkv-prefill-l4", "0", "--hkv-hot", "512", "--hkv-top-blocks", "48", "--hkv-max-paged", "512"], tmp / f"logits_hkv0_n{n_facts}.bin"),
            ]
            if n_facts in (50, 200, 500):
                mode_specs.append(("cls+spill-l4", "cls-zero-ttt", ["--spill-l4", "1", "--hkv-prefill-l4", "1", "--hkv-hot", "512", "--hkv-top-blocks", "48", "--hkv-max-paged", "512"], None))

            ref_logits = None
            for label, mode, extra, lpath in mode_specs:
                rows, wall_s = run_nano_eval(args.nano, args.model, mode, ctx_path, q_path, extra, dump_logits=lpath)
                summ = summarize_run(rows, queries, wall_s)
                if label == "full-kv" and lpath and lpath.exists():
                    ref_logits = read_f32_logits(lpath)
                elif ref_logits is not None and lpath and lpath.exists():
                    kl, top1 = kl_and_top1(ref_logits, read_f32_logits(lpath), len(queries))
                    summ["kl_vs_full"] = round(kl, 4)
                    summ["top1_vs_full"] = round(top1, 4)
                entry["modes"][label] = summ
                print(
                    f"  N={n_facts:3d} | {label:16s} | acc={summ['hits']:2d}/{summ['total']:2d} ({summ['acc']*100:5.1f}%) "
                    f"| q_ms={summ['mean_query_ms']:6.1f} (box={summ['mean_l4_box_ms']:4.1f}, nvme={summ['mean_l4_nvme_ms']:4.1f}) "
                    f"| dec={summ['mean_decode_tok_s']:5.1f} t/s | kv={summ['warm_live_mib']:6.1f} MiB "
                    f"| metal={summ['metal_post_q_mib']:6.1f} MiB | hostL4={summ['hkv_host_mib']:.3f} MiB"
                    + (f" | KL={summ['kl_vs_full']:.4f}" if "kl_vs_full" in summ else ""),
                    flush=True,
                )
            results["anti_saturation"].append(entry)

        # =====================================================================
        # SUITE 2 & 3: Scaling (16K, 32K, 64K, 128K) + Persistent NANOHKV1 Resume
        # =====================================================================
        print("\n=== SUITE 2 & 3: Context Scaling + Caveat #1 Latency + Caveat #3 NANOHKV1 Cold Resume ===", flush=True)
        lengths = [(16_000, 45_000), (32_000, 90_000), (64_000, 180_000)]
        if not args.skip_128k:
            lengths.append((128_000, 360_000))

        for target_toks, target_chars in lengths:
            n_facts = 20
            text, facts, receipt = build_incompressible_context(corpus, target_chars, n_facts, args.seed + target_toks)
            ctx_path = tmp / f"ctx_L{target_toks}.txt"
            ctx_path.write_text(text, encoding="utf-8")
            queries = select_eval_queries(facts, args.queries)
            q_path = tmp / f"queries_L{target_toks}.jsonl"
            with q_path.open("w", encoding="utf-8") as f:
                for q in queries:
                    f.write(json.dumps({
                        "id": q["id"],
                        "query": q["query"],
                        "query_symbols": q["query_symbols"],
                        "max_tokens": q["max_tokens"],
                    }) + "\n")

            sc_entry = {"target_tokens": target_toks, "corpus": receipt, "modes": {}}

            for label, mode, extra, lpath in [
                ("full-kv", "full-kv", [], tmp / f"logits_full_L{target_toks}.bin" if target_toks <= 64_000 else None),
                ("hkv-l4", "hkv-l4", ["--hkv-prefill-l4", "1", "--hkv-hot", "512", "--hkv-top-blocks", "48", "--hkv-max-paged", "512"] + (["--save-hkv", str(tmp / f"cart_L{target_toks}")] if target_toks == 64_000 else []), tmp / f"logits_hkv_L{target_toks}.bin" if target_toks <= 64_000 else None),
            ]:
                rows, wall_s = run_nano_eval(args.nano, args.model, mode, ctx_path, q_path, extra, dump_logits=lpath)
                summ = summarize_run(rows, queries, wall_s)
                if label == "hkv-l4" and target_toks <= 64_000:
                    ref_p = tmp / f"logits_full_L{target_toks}.bin"
                    if ref_p.exists() and lpath and lpath.exists():
                        kl, top1 = kl_and_top1(read_f32_logits(ref_p), read_f32_logits(lpath), len(queries))
                        summ["kl_vs_full"] = round(kl, 4)
                        summ["top1_vs_full"] = round(top1, 4)
                sc_entry["modes"][label] = summ
                print(
                    f"  L={summ['context_tokens']:6d} | {label:8s} | acc={summ['hits']:2d}/{summ['total']:2d} ({summ['acc']*100:5.1f}%) "
                    f"| prefill={summ['prefill_ms']:7.1f} ms ({summ['prefill_tok_s']:6.0f} t/s) "
                    f"| q_ms={summ['mean_query_ms']:6.1f} (box={summ['mean_l4_box_ms']:4.1f}, nvme={summ['mean_l4_nvme_ms']:4.1f}) "
                    f"| dec={summ['mean_decode_tok_s']:5.1f} t/s | kv={summ['warm_live_mib']:6.1f} MiB "
                    f"| metal={summ['metal_post_q_mib']:6.1f} MiB | nvme={summ['hkv_nvme_mib']:6.1f} MiB | hostL4={summ['hkv_host_mib']:.3f} MiB",
                    flush=True,
                )

            # Suite 3: Cold-start NANOHKV1 cartridge reload at 64K!
            if target_toks == 64_000:
                cart_dir = tmp / f"cart_L{target_toks}"
                reload_logits_path = tmp / f"logits_reload_L{target_toks}.bin"
                rows_rl, wall_rl = run_nano_eval(
                    args.nano,
                    args.model,
                    "hkv-l4",
                    None,
                    q_path,
                    ["--load-hkv", str(cart_dir), "--hkv-hot", "512", "--hkv-top-blocks", "48", "--hkv-max-paged", "512"],
                    dump_logits=reload_logits_path,
                )
                summ_rl = summarize_run(rows_rl, queries, wall_rl)
                live_l = read_f32_logits(tmp / f"logits_hkv_L{target_toks}.bin")
                rl_l = read_f32_logits(reload_logits_path)
                assert all(math.isfinite(x) for x in live_l) and all(math.isfinite(x) for x in rl_l)
                max_diff = max(abs(a - b) for a, b in zip(live_l, rl_l))
                kl_rl, top1_rl = kl_and_top1(live_l, rl_l, len(queries))
                live_prefill_ms = sc_entry["modes"]["hkv-l4"]["prefill_ms"]
                speedup = live_prefill_ms / max(0.01, summ_rl["hkv_load_ms"])
                results["cartridge_resume"] = {
                    "context_tokens": summ_rl["context_tokens"],
                    "cartridge_total_mib": round(dir_size_bytes(cart_dir) / (1024 * 1024), 2),
                    "manifest_mib": round((cart_dir / "manifest.nhkv").stat().st_size / (1024 * 1024), 2),
                    "live_prefill_ms": live_prefill_ms,
                    "hkv_save_ms": sc_entry["modes"]["hkv-l4"]["hkv_save_ms"],
                    "cold_load_ms": summ_rl["hkv_load_ms"],
                    "cold_resume_speedup_x": round(speedup, 1),
                    "max_abs_logit_diff": max_diff,
                    "kl_vs_live": round(kl_rl, 8),
                    "top1_vs_live": round(top1_rl, 4),
                    "acc": summ_rl["acc"],
                    "hits": summ_rl["hits"],
                    "total": summ_rl["total"],
                    "mean_query_ms": summ_rl["mean_query_ms"],
                }
                print(
                    f"  [NANOHKV1 RESUME L={summ_rl['context_tokens']}] "
                    f"prefill={live_prefill_ms:.1f} ms -> cold_load={summ_rl['hkv_load_ms']:.2f} ms ({speedup:.1f}x faster!) "
                    f"| save={sc_entry['modes']['hkv-l4']['hkv_save_ms']:.1f} ms | disk={results['cartridge_resume']['cartridge_total_mib']:.1f} MiB "
                    f"(manifest={results['cartridge_resume']['manifest_mib']:.1f} MiB) "
                    f"| acc={summ_rl['hits']}/{summ_rl['total']} | max_logit_diff={max_diff:.2e} | KL={kl_rl:.2e}",
                    flush=True,
                )

            results["scaling"].append(sc_entry)

    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full JSON receipts to {args.out_json}")


if __name__ == "__main__":
    main()
