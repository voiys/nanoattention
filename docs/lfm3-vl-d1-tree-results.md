# LFM3-VL, d1-2B, and Tree-DFlash2 — M5 Ultra Results

Branch: `feat/lfm3-vl-d1-tree` (base `upstream/main` = `9a6e424`, v0.3.90).

## Scope

- **Track 1 — Multimodal & System One:**
  - Native `LFM3-VL-2B` vision encoder (`src/mega/lfm3_vision.{metal,zig}`) and multimodal CLI wiring (`src/mega/lfm3.zig`, `src/mega/vision.zig`).
  - Native `LiquidAI/d1-2B` single-pass decision engine (`src/mega/d1.{metal,zig}`, `nano decide`): `state`/`set` masked flash attention (`mk_d1_full_attn_flash128`), all 7 typed primitives (`noul`, `choice`, `score`, `text`, `number`, `date`, `estimate`) plus `box`/`boxes`, `pack_set`, `calibration.json` temperatures/tables, strict `parsing.py` number/date/unit parity, and `output_tokens: 0`.
- **Track 2 — Speculative Decoding:**
  - Dynamic Tree-DFlash2 for `LFM3-1.7B` and `LFM3-VL-2B` (`src/mega/dflash2_tree.metal`, `src/mega/dflash2.zig`, `src/mega/exec.zig`): connected best-first tree builder, masked tree verify + commit for conv rings and KV caches, zero-TG-staging 2-row-bank `dspark M=16` Q4/BF16 GEMMs (4-byte-aligned `uint` loads compatible with `d1-2B`'s `p.w % 16 == 4` safetensors layout), `mk_lfm3_tree_add_norm`, and single-command-buffer commit/propose pipelining.

## Checkpoints on `feat/lfm3-vl-d1-tree`

- `bc2d248` — `feat(lfm3): add LFM3-VL-2B vision encoder, multimodal CLI, and desktop preset` (Wave 0+1, `T15`)
- `c5a1832` — `feat(d1): add LiquidAI d1-2B System One single-pass decision engine` (Wave 2, `T16`)
- `eb8e8fa` — `feat(lfm3): add dynamic Tree-DFlash2 speculative decoding for LFM3 and LFM3-VL` (Wave 3, `T17`)
- `f271b48` — `perf(lfm3,d1): flash-tiled d1 attention, dspark M=16 Q4/BF16 GEMMs, and Tree-DFlash2 pipelining` (Wave 4A)
- `b221c72` — `fix(lfm3,d1): address Wave 4 hostile audit findings` (Wave 4C)
- `e3634b5` — `fix(d1): close remaining parsing.py date/unicode edge cases` (Wave 4C delta sign-off fix)
- `ea92339` — `perf(lfm3): add Metal 4 NAX kernels, fast DFlash2/d1, and tree fusions` (Wave 5, `T19`)
- `5a616f4` — `fix(lfm3): address Wave 5 Neon review findings` (Wave 5 fixup)
- `55782d3` — `perf(d1): add 64x64 dev-KV NAX attention and exact state-mode prefix cache` (Wave 6, `T20`)
- `6382b2f` — `fix(d1): address Wave 6 Neon review findings` (Wave 6 fixup)

## Measured M5 Ultra Results (`ReleaseFast`)

### `LiquidAI/d1-2B` (`nano decide`, `output_tokens: 0`)

#### Cold default `set` mode (Wave 2 → Wave 4C → Wave 5 → Wave 6)

Wave 2 measured at `c5a1832`, Wave 4C at `b221c72`, Wave 5 at `5a616f4`, and Wave 6 at `55782d3` (`--bench 5`; `3.8K` on Wave 6 uses the 3,681-token fixture `d1_38k_1q.json`, `6382b2f` spot-checked at `201.151 ms`, `urgent: 0.996183`):

| Workload | Wave 2 (`c5a1832`) | Wave 4C (`b221c72`) | Wave 5 (`5a616f4`) | Wave 6 (`55782d3`) median (min–max) | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| 1Q (`noul`, 46 tok W6) | 13.4 ms | 13.648 ms | — | **12.963 ms** (12.873–13.114) | `output_tokens: 0` |
| 3Q (`noul`+`choice`+`score`, 122 tok W6) | 24.5 ms | 30.618 ms | — | **16.252 ms** (16.213–16.278) | `output_tokens: 0` |
| All-7 text (296 tok W6) | — | 67.093 ms | — | **21.599 ms** (21.573–21.625) | **3.11×** vs W4C; `Acme Corp`, `$1,234.50`, `2026-11-15`, `est_risk: 80` |
| Image + 5Q (725 tok W6) | 109.1 ms | 107.746 ms | — | **40.821 ms** (40.764–40.874) | **2.64×** vs W4C; red square + blue circle localized, `count: 2` |
| 3.8K context (`noul`, 3,681 tok W6) | 1,041 ms | 722.734 ms | 223.375 ms | **201.132 ms** (200.550–201.209) | **3.59×** vs W4C, **5.18×** vs W2 via `mk_m4_d1_full_attn_nax_64x64` (`urgent: 0.996183` vs W5 `0.996193`) |
| 3.8K context (`NANO_LFM3_FP16_W=0`) | — | — | — | **237.787 ms** (237.197–238.136) | Zero-RAM `q4_mac` prefill + 64×64 dev-KV NAX (`urgent: 0.996183`) |

#### Exact `--attention state` prefix cache (`55782d3`, `6382b2f` spot-check)

Prefix caching runs strictly in `.state` and `.causal` modes (never `.set` or `.prompt`; verified `--attention set` gives `max_diff=0.000e+00`, `200.668 ms` vs `200.747 ms` `--no-prefix-cache`). Conv and sliding-window (`window=256`) `.ring` tails are snapshotted/restored alongside full-attention KV caches and split-buffer pointer logits:

| Workload (`--attention state`) | Input tokens | Uncached (`--no-prefix-cache`) | Cached (`--bench 5`) | Speedup | Max diff |
| --- | ---: | ---: | ---: | ---: | ---: |
| All-7 text (`noul`..`estimate` + pointers) | 698 | 110.624 ms | **88.022 ms** | 1.26× | `2.387e-04` |
| 3.8K 1Q (`noul`) | 3,681 | 200.644 ms | **14.431 ms** | **13.90×** | `3.001e-05` |
| 3.8K 3Q (`noul` + `text` + `date` pointers) | 11,059 | 602.776 ms | **42.258 ms** | **14.26×** | `1.569e-04` |
| Image + 5Q (`noul` + `box` + `boxes`) | 1,065 | 94.307 ms | **86.293 ms** | 1.09× | `1.000e-03` |

Post-fixup (`6382b2f`) spot-check: `3.8K state` `201.134 ms` uncached → **`14.466 ms`** cached (`max_diff=3.001e-05`); `3.8K set` `201.151 ms` (`urgent: 0.996183`); `img+5Q state` `86.057 ms` (`count: 2`).

Live `parsing.py` spot-check on `b221c72` matched reference Python output identically (`"$1,234.50"` → `1234.5` `"$"`, conflicting `"1.234"` in mixed EUR/USD context → `null`, `"Tue, 20 octobre 2026"` → `"2026-10-20"`, `"2026-10-20T14:30:00Z"` → `"2026-10-20T14:30:00+00:00"`). `d1_req_all.json` was also spot-checked after `e3634b5` (identical answers, `output_tokens: 0`).

### `LFM3-1.7B + DFlash2` (Tree-DFlash2)

#### Wave 6 (`55782d3`) vs Wave 4C (`b221c72`) (128-token greedy, 100% `reply_ids` parity)

Prompts:
- `prose`: "Write a concise paragraph explaining how bicycles stay upright while moving." (plain: `425.2 tok/s` W6 / `406.2 tok/s` W4C)
- `code`: "Write a Python function quicksort(arr) with type hints and a short docstring." (plain: `424.9 tok/s` W6 / `408.2 tok/s` W4C)
- `math`: "Solve step by step: if 3x + 7 = 28, what is 5x - 4?" (plain: `425.1 tok/s` W6 / `408.1 tok/s` W4C)

| Prompt | Config | Wave 4C tok/s (ms/cyc) | Wave 6 tok/s (ms/cyc) | Mean step | Greedy parity |
| --- | --- | ---: | ---: | ---: | :---: |
| `prose` | `tree=7` (`M=8`) | 387.3 (7.81) | **549.4** (5.50) | 3.05 | PASS (`diff=None`) |
| `prose` | `tree=15` (`M=16`) | 510.4 (7.54) | **516.5** (7.45) | 3.88 | PASS (`diff=None`) |
| `code` | `tree=7` (`M=8`) | 812.0 (5.78) | **855.5** (5.48) | 4.73 | PASS (`diff=None`) |
| `code` | `tree=15` (`M=16`) | 796.5 (7.66) | **811.1** (7.52) | 6.15 | PASS (`diff=None`) |
| `math` | `tree=7` (`M=8`) | 1,084.8 (5.85) | **1,154.1** (5.50) | 6.40 | PASS (`diff=None`) |
| `math` | `tree=15` (`M=16`) | 1,053.8 (7.53) | **1,052.2** (7.54) | 8.00 | PASS (`diff=None`) |

Wave 5 fixup (`5a616f4`) spot-checked `code tree=7` at `856.6 tok/s` and `math tree=7` at `1,152.5 tok/s` (`diff=None`). Wave 4C sampled (`temp=0.6/k50`, `tree=15`) also ran at `388.5` (`prose`), `542.3` (`code`), and `944.4 tok/s` (`math`).

#### Wave 3 → Wave 4A (`eb8e8fa` → `f271b48`) cycle-time comparison (prior benchmark prompts)

| Prompt | Wave 3 (`eb8e8fa`) | Wave 4A (`f271b48`) | Best `tree` |
| --- | --- | --- | :---: |
| `prose` (plain `408.5 tok/s`) | 170.1 tok/s (`16.6 ms/cyc`) | **382.5 tok/s** (`7.22 ms/cyc`, step `2.78`) | `15` |
| `code` | 479.3 tok/s (`10.6 ms/cyc`) | **509.8 tok/s** (`5.79 ms/cyc`, step `2.98`) | `7` |
| `math` | 681.7 tok/s (`11.0 ms/cyc`) | **806.3 tok/s** (`5.83 ms/cyc`, step `4.74`) | `7` |

Optimal tree size on `LFM3-1.7B` stays at `tree=7` (`M=8`, `~5.48–5.50 ms/cyc`) and `tree=15` (`M=16`, `~7.45–7.54 ms/cyc`). `tree=20` (`M=21`) exceeds the `M <= 16` `dspark` fast path and falls back to `mk_q4_g64_prefill_32x16` (`~12.1–12.6 ms/cyc`).

### `LFM3-VL-2B + DFlash2` (`g=32` target + Q8 `embed_tokens`)

| Run | Workload | Plain tok/s | Spec tok/s | Mean step | ms/cycle | Greedy parity |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| Wave 4A (`f271b48`) | image `tree=15` | 346.7 | 259.8 | 4.43 | 16.49 | PASS |
| Wave 4C (`b221c72`) | image `tree=15` (26 tok) | 348.2 | 217.8 | 3.71 | 16.40 | PASS |
| Wave 5 fixup (`5a616f4`) | code `tree=15` | — | **433.9** | 3.37 | — | PASS (`diff=None`) |
| Wave 5 fixup (`5a616f4`) | image `tree=7` | — | **546.1** | 4.00 | — | PASS (`diff=None`) |
| Wave 6 (`55782d3`) | code `tree=15` | 352.7 | **432.4** | 3.37 | **7.71** | PASS (`diff=None`) |
| Wave 6 (`55782d3`) | image `tree=7` | 352.8 | **549.8** | 4.00 | **6.97** | PASS (`diff=None`) |
| Wave 6 (`55782d3`) | image `tree=15` | 352.8 | **458.5** | 4.00 | **8.36** | PASS (`diff=None`) |

`image tree=7` hits **`549.8 tok/s`** (**1.56×** vs plain `352.8 tok/s` and **2.52×** vs Wave 4C `217.8 tok/s`) after adding dedicated `g=32` `dspark` / tree fusions (`nt1_s4` GLU win over `nt1_s8`), Q8 `g=32` `unembed`, and `B <= 8` draft MLP gating.

## Verification & Audits

- **MSL 3.2 purity (`55782d3`):** `(! grep -inE "metal_tensor|matmul2d|bfloat|mpp::" src/mega/dflash2_tree.metal src/mega/d1.metal src/mega/lfm3_vision.metal)` → zero hits (`MSL_PURE_OK`).
- **Metal runtime compile (`55782d3`):** Objective-C `newLibraryWithSource` (`MTLMathModeSafe`) across all 23 embedded files in `gpu.source` → `MSL32_OK (1109 functions)`, plus `src/mega/lfm3_m4.metal` → `MSL40_OK (1135 functions)`.
- **Build & Lean proofs (`6382b2f`):** `mise x zig@0.17.1 lean@4.35.0 -- zig build -Doptimize=ReleaseFast` → exit 0 (`BUILD_OK`, Lean resident proofs verified).
- **Unit tests (`6382b2f`):** `mise x zig@0.17.1 lean@4.35.0 -- zig build test` → **216/217 mega pass** (including `forwardD1Prefix + forwardD1Delta` across conv + sliding-window + full-attention `.ring` tails and stale-snapshot rejection); only failure is the known pre-existing `inkling2_loop.zig:1234` `d2_gate` spin timeout flake on M5 (`redos=2, spins=200000/200000`). Cohere 49/49 passed on `5a616f4` (untouched in Wave 6).
- **Gemini 4 reviews:**
  - Wave 4B Audit A (`gemini-4-neon` xhigh) and Audit B (`gemini-helium` xhigh) resolved in `b221c72`; delta sign-offs (`gemini-4-neon` high) resolved in `e3634b5` → **`VERDICT: PASS`**.
  - Wave 5 review (`gemini-4-neon` high, `6e8816c..ea92339`) → **`VERDICT: PASS`** (zero blockers; 3 medium + 2 low resolved in `5a616f4`).
  - Wave 6 review (`gemini-4-neon` high, `5a616f4..55782d3`) → **`VERDICT: PASS`** (zero blockers; `lfm3_m4.metal` and `d1.metal` clean; 3 medium + 2 low hardening fixes resolved in `6382b2f`: monotonic `EncodedBatch.id` + `Engine.engine_id`, error-path Metal 4 drain before temp buffer free, `.conv` capacity clamp, and `d1_prefix_gen` bumps in `syncDerivedCaches`/`seedKvBuffers`).
