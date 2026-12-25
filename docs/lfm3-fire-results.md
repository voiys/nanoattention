# LFM3 on Checked FireLang — M5 Ultra Results

Standalone pure checked FireLang + Metal runtime for `LiquidAI/LFM3-1.7B-MLX-4bit` (`Q4 g=64`) and `LiquidAI/LFM3-VL-2B-MLX-4bit` (`Q4 g=32` + `Q8 g=32` tied `embed_tokens`), off `upstream/main` (`9a6e424`) with zero edits to `src/mega/` or existing tracked files.

All numbers below were measured on Apple M5 Ultra with `LFM_SKIP_AIR=1 ./scripts/build_lfm3_fire.sh`.

## 1. Checked-mode builds, proofs, and shaders

| Binary | Checked Source Bytes | Limit | Axioms | Mach-O | Runtime Deps |
| --- | ---: | ---: | --- | ---: | --- |
| `build/lfm3/nano-lfm3` | `219,416 B` | `262,144 B` (`42.7 KB` headroom) | `mode: checked`, `proof: verified`, `non_standard_symbols: none` | `298K` | Apple frameworks only (0 Python / Torch / Zig) |
| `build/lfm3/nano-lfm3-vision` | `60,285 B` | `262,144 B` | `mode: checked`, `proof: verified`, `non_standard_symbols: none` | `170K` | Apple frameworks only (0 Python / Torch / Zig) |

Metal shaders compiled with `MTLMathModeSafe` (0 warnings):

| Shader | Target Standard | Purity | Kernels + PSOs |
| --- | --- | --- | ---: |
| `src/lfm3/lfm3_kernels_m3.metal` | MSL 3.2 | 0 MSL 4.0 symbols | 48 |
| `src/lfm3/lfm3_kernels_m4.metal` | MSL 4.0 (MPP NAX) | Metal 4.0 | 15 |
| `src/lfm3/lfm3_vision.metal` | MSL 3.2 | 0 MSL 4.0 symbols | 14 |

## 2. Tokenizer and `B=1` AR parity vs Zig `nano run`

- **Tokenizer:** `8/8` exact match vs `./zig-out/bin/nano tokenize` (ASCII, contractions, `\n\n`, `\r\n`, UTF-8 accents/CJK/Korean/emoji, `<think>...</think>`, ChatML `<|im_start|>`, numbers/whitespace).
- **ChatML template:** `22/22` exact match vs Zig `nano run --no-think`.

| Model | Parity (`m4 == m3 == zig`) | Throughput (`B=1` AR) | Load / Warmed Prefill |
| --- | --- | ---: | --- |
| `LFM3-1.7B-MLX-4bit` (`Q4 g=64`) | `48/48` exact | `405–415 tok/s` | `60 ms` load, `9 ms` warmed prefill |
| `LFM3-VL-2B-MLX-4bit` (`Q4 g=32` + `Q8 g=32`) | `39/39` exact | `441–455 tok/s` | `73 ms` load |

## 3. `B=1` dynamic Tree-DFlash2 (`--warmup`, exact AR parity)

| Model | Workload (tokens) | AR (tok/s) | `t7` (tok/s, accept) | `t15` (tok/s, accept) | Speedup vs AR |
| --- | --- | ---: | ---: | ---: | ---: |
| `LFM3-1.7B` | `prose` (102 tok) | `405.4` | `621.1` (`3.80`) | `692.3` (`5.31`) | `1.71×` |
| `LFM3-1.7B` | `code` (128 tok) | `403.1` | `495.0` (`2.84`) | `493.3` (`3.53`) | `1.23×` |
| `LFM3-1.7B` | `math` (128 tok) | `400.6` | `606.0` (`3.70`) | `656.3` (`5.04`) | `1.64×` |
| `LFM3-VL-2B` | `code` (111 tok) | `441.2` | — | `477.8` (`3.44`) | `1.08×` |

- **Determinism & M4 vs M3 (`LFM3-1.7B` `code`, first 64 tok × 4 runs):** `t7_m4`, `t15_m4` (`771.4 tok/s`, `accept_mean=6.00`), and `t15_m3` (`344.4 tok/s`, `accept_mean=6.00`) are all `4/4` bit-identical deterministic with exact AR parity (`2.24×` M4 vs M3).
- **Multimodal vision (`LFM3-VL-2B`, `shapes.png`):** `nano-lfm3-vision` encodes `64` image tokens to `LFVF0001` in `203 ms`; `nano-lfm3 --image-feats` produces `'Red square and blue circle.'` at `496.5 tok/s` (AR) and `498.6 tok/s` (`t7`, exact parity).

## 4. Batched AR & Cascade shared-prefix scaling (64 tokens)

### `LFM3-1.7B-MLX-4bit` (all exact `B=1` parity)

| Batch `B` | M4 NAX (tok/s) | M3 `--force-m3` (tok/s) | M4 / M3 |
| ---: | ---: | ---: | ---: |
| 1 | `407.8` | — | — |
| 4 | `797.7` | — | — |
| 8 | `1,585.5` | — | — |
| 16 | `2,588.6` | — | — |
| 32 | `3,345.0` | `810.1` | `4.13×` |
| 64 | `5,408.4` | `1,409.2` | `3.84×` |
| 128 | `8,868.4` | — | — |
| 256 | `13,125.3` | — | — |

32-token burst at `B=256`: **`13,539.9 tok/s`** (`21 ms` Cascade prefill).

### `LFM3-VL-2B-MLX-4bit` Cascade

| Batch `B` | M4 NAX (tok/s) | Parity vs `B=1` |
| ---: | ---: | --- |
| 8 | `1,984.6` | exact |
| 32 | `3,443.6` | 34/34 exact, 1-token BF16 tie-break at tok 34 (`3147` vs `20`, EOS at 38) |
| 64 | `5,643.9` | 34/34 exact, 1-token BF16 tie-break at tok 34 (`3147` vs `20`, EOS at 38) |
| 128 | `8,860.9` | 34/34 exact, 1-token BF16 tie-break at tok 34 (`3147` vs `20`, EOS at 38) |

At `B >= 32` on `LFM3-VL-2B`, M4 NAX casts activations to BF16 while `B=1` GEMV uses FP32, causing that single tie-break at token 34.

### Batched Tree-DFlash2 (`LFM3-1.7B`, `t7`, 32 tokens)

| Batch `B` | Throughput (tok/s) | `accept_mean` | Parity |
| ---: | ---: | ---: | --- |
| 2 | `828.9` | `5.20` | exact |
| 4 | `828.3` | `5.20` | exact |
| 8 | `826.5` | `5.20` | exact |

Batched Tree-DFlash2 currently executes per-slot verification sequentially, so aggregate throughput stays around `~828 tok/s` while batched AR scales to `13,540 tok/s`.

## 5. Continuous batching & OpenAI HTTP/SSE (`tools/lfm3_fire_adapter.py`)

- **Direct `--serve-batch` NDJSON test:** staggered arrival (`101`, `102`, `103`), mid-flight `cancel` (`104`), and slot reuse produced `100%` exact `B=1` parity.
- **Offline self-test:** `python3 tools/lfm3_fire_adapter.py --self-test` -> `SELF-TEST PASS`.
- **Live HTTP/SSE smoke (`127.0.0.1`):** `8` concurrent SSE clients served in `133.9 ms` total (all 8 exact arithmetic replies); multimodal `LFM3-VL-2B` request (`data:image/png;base64,...`) returned `'Red square and blue circle.'`.
- **Auth policy:** non-loopback bind without `NANOATTENTION_API_KEY` fails closed (`rc=2`).

## 6. Build and serving commands

Build both checked binaries:

```sh
LFM_SKIP_AIR=1 ./scripts/build_lfm3_fire.sh
```

Serve on loopback:

```sh
python3 tools/lfm3_fire_adapter.py \
  --model /Users/voiys/models/LFM3-1.7B-MLX-4bit \
  --bin build/lfm3/nano-lfm3 \
  --vision-bin build/lfm3/nano-lfm3-vision \
  --shaders src/lfm3 \
  --host 127.0.0.1 --port 8080 --max-batch 32 --max-ctx 4096
```

Serve on a Tailscale IP (auth required for non-loopback binds; swap `--model` to `LFM3-VL-2B-MLX-4bit` for multimodal):

```sh
NANOATTENTION_API_KEY=<secret> python3 tools/lfm3_fire_adapter.py \
  --model /Users/voiys/models/LFM3-1.7B-MLX-4bit \
  --bin build/lfm3/nano-lfm3 \
  --vision-bin build/lfm3/nano-lfm3-vision \
  --shaders src/lfm3 \
  --host <tailscale-ip> --port 8080 --max-batch 32 --max-ctx 4096
```
