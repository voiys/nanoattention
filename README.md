# nanoattention

nanoattention runs language, vision, and speech models locally on Apple Silicon through one Mac executable, `nano`. [Download the macOS CLI](https://github.com/justrach/nanoattention/releases/latest/download/nano-aarch64-macos.tar.gz), extract it into its own directory, and run `./nano --help`. The prebuilt CLI requires macOS 15 or later.

| Command | What you can run |
| --- | --- |
| `./nano run`, `./nano chat` | Chat with Nanbeige4.3-3B (`--draft` with DFlash2), Qwen4-35B-A3B (`--draft` with DFlash2), Liquid AI LFM3, or Thinking Machines Inkling 2 Mini. Qwen4 and Inkling also accept image prompts. LFM2.5 and supported Qwen checkpoints have token-level inference. |
| `./nano flint` | Generate tokens with Recursive Flint (1.0 and 1.1) or reuse its KV cache in a persistent session. |
| `./nano transcribe` | Transcribe an English WAV file with NVIDIA Parakeet Unified English 0.6B, or transcribe 14 languages (WAV or live `--stdin --stream` raw PCM) with Cohere Transcribe 2.0 Nano. |
| `./build/glimmer/nano-glimmer` | Run Muse-Glimmer-1.5-30B-INT4 (with optional DFlash2 speculative decoding) using a pure checked Firelang (`v0.0.3.12`) + Metal 3.2/4.0 + public CoreML/IOSurface runtime. |
| `./zig-out/bin/nano-ideogram` | Generate and edit images with Ideogram 4.6 dev (DiT + Qwen3-VL text encoder + Flux2 VAE) up to 4096×4096 on Metal 3.2/4.0. [Guide and benchmarks](docs/IDEOGRAM.md). |

## Transcribe a WAV file

For English with punctuated, cased output, download the self-hosted [Parakeet Q8_0 GGUF](https://codegraff.com/parakeet) (mirrored from [`handy-computer/parakeet-unified-en-0.6b-gguf`](https://huggingface.co/handy-computer/parakeet-unified-en-0.6b-gguf) under the NVIDIA Open Model License) into the directory containing `nano`. Convert the weights once, then transcribe a clip.

```sh
curl -fLO https://codegraff.com/parakeet/download.sh && sh download.sh
./nano convert parakeet-unified-en-0.6b-gguf/parakeet-unified-en-0.6b-Q8_0.gguf checkpoint/
./nano transcribe checkpoint/ clip.wav
```

For 14-language ASR (`ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh`) with automatic language detection, download the pre-converted [Cohere Transcribe 2.0 Nano Q8_0 checkpoint](https://codegraff.com/cohere-transcribe) (Apache-2.0, derived from [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)) and transcribe directly with no conversion step:

```sh
curl -fLO https://codegraff.com/cohere-transcribe/download.sh && sh download.sh
./nano transcribe cohere-transcribe-2.0-nano-q8/ clip.wav

# Stream live raw 16 kHz mono PCM from stdin (--pcm-format=s16le default or f32le)
mic-stream | ./nano transcribe cohere-transcribe-2.0-nano-q8/ --stdin --stream --pcm-format=s16le
```

To keep either checkpoint elsewhere, pass its path before the WAV or set `NANO_PARAKEET_MODEL`. Parakeet processes one clip at a time, up to about two minutes; Cohere Transcribe chunks longer audio automatically, supports live `--stdin --stream` PCM transcription, and compiles to a standalone iOS Metal static library (`libcohere.a`). [Parakeet guide and benchmarks](docs/PARAKEET.md) · [Cohere Transcribe guide and benchmarks](docs/COHERE_TRANSCRIBE.md)

## Generate text

Download the [LFM3 4-bit checkpoint](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) and point `nano` at the directory containing its weights and tokenizer.

```sh
./nano run /path/to/LFM3-1.7B-MLX-4bit "Why is the sky blue?"
```

Use `./nano chat` with the same directory for an interactive session. For [Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) (BF16, `oQ8e`, or MLX 4-bit) or Qwen4-35B-A3B with DFlash2 speculative decoding:

```sh
./nano run /path/to/Nanbeige4.3-3B-MLX-4bit --draft /path/to/Nanbeige4.3-3B-Dflash2 --knobs nanbeige "Write an LRU cache in Python"
./nano run /path/to/Qwen4-35B-A3B-MLX-4bit --draft /path/to/Qwen4-35B-A3B-Dflash2 "Write an LRU cache in Python"
```

For image prompts or MLX 4-bit Inkling checkpoints, use Qwen4-35B-A3B or the [Inkling 2 Mini checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (or an `mlx-lm` export such as `mlx-community/Inkling-2-Mini-4bit`) and pass `--image photo.jpg` to `./nano run`. For Recursive Flint, provide a JSON array of input token IDs with either [Flint 1.1](https://huggingface.co/RecursiveSI/flint-v1.1-int4) (`group_size=32` INT4) or the [tested Flint 1.0 INT4 checkpoint](https://codegraff.com/flint) (`group_size=64` INT4).

```sh
./nano flint generate /path/to/flint-v1.1-int4 --tokens-file prompt.json --max-tokens 32
```

For [Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) with [DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) speculative decoding, build the standalone pure checked Firelang (`v0.0.3.12` @ `48b8861`, `justrach/firelang#107` @ `8d91a1d`, `justrach/firelang#111` @ `8836a14`, NO `--system`) + 100% public Metal 3.2/4.0 + CoreML/IOSurface binary (`nano-glimmer`, `252,784 B` checked Fire, zero private `_ANEClient` SPIs). On Apple M3 Ultra (all runs `contended: false`, `0` GPU recoveries on `nano-glimmer`), **Climb 12** (fused `KS=2` decode SwiGLU, hoisted `gs64`/`Table16` inner loop, vectorized `post_res_v4`, wave-aligned M4 MPP Split-K, shared-stage TG-half Q4 prefill GEMM, FP16-aligned 2-pass MLP, KV-head-outer PP-FA, and tiled ANE bridge on top of Climb 11's AGX DAG-hardened runtime) vs live mutually-exclusive interleaved **Official Splash `1.9.1` (`4250b86`, `--max-context 36864`)**:
- **Short/Medium Decode (`6` prompts, temp=0, 3 reps, `0%` drift)**: **sweeps 6/6** on BF16/`gs64` draft (`math_128t` **`151.20`** vs `121.81` **`+24.13%`**, `code_gen` **`99.44`** vs `86.84` **`+14.51%`**, `bst_coding_512t` **`132.00`** vs `121.49` **`+8.65%`**, `math_reasoning` **`130.66`** vs `102.11` **`+27.96%`**, `json_tool` **`121.77`** vs `101.17` **`+20.36%`**, `tech_prose` **`63.06`** vs `56.59` **`+11.43%`**), and **sweeps 3/3** against Splash `1.9.1 --draft-model` INT4 (`math_128t` **`154.90`** vs `135.52` **`+14.30%`**, `code_gen` **`102.32`** vs `84.88` **`+20.55%`**, `bst_coding_512t` **`123.28`** vs `118.16` **`+4.33%`**).
- **Long-Context Decode (`16K / 24K / 32K → 128t`, BF16 KV)**: beats **both** Splash `1.9.1` default `int8` KV and `--kv-format q4_gs32_zpf16` at `16K` (**`65.94` `gs64` / `80.15` `INT4`** vs `63.89` `int8` / `60.52` `q4`) and `24K` (**`99.53` / `99.68` tok/s** vs `55.45` `int8` `+79.5%` / `68.24` `q4` `+45.9%`), runs faster verify `ms/step` than Splash `int8` KV at all 3 lengths (`41.69–49.93` vs `46.23–53.28 ms/step`), and beats Splash `q4` at `32K` (`66.94` / `66.13` vs `53.95 tok/s`, `+24.1%` / `+22.6%`).
- **Uncached Prefill (`1K–32K`, 3 reps)**: pure-GPU `--disable-ane` **sweeps 6/6** against Splash `1.9.1 --disable-ane` (**`366.04 / 366.56 / 365.16 / 354.62 / 356.02 / 300.46 tok/s`**, **`+1.05%` to `+3.66%`** across all 6 lengths); 100% public `CoreML` hybrid ANE hits **`498.81 / 507.95 / 499.48 / 486.61 / 475.52 / 462.23 tok/s`** (`0%` drift, **beating** Splash `1.9.1` private `_ANEClient` at `32K` by **`+2.11%`** `462.23` vs `452.66`, within `-1.84%` at `1K` and `-4.57% to -5.51%` at `4K–24K`) with `cos=0.999928–1.000000` and `5/5` exact positional & set top-5 across `512–24,576t`.
- **Warm `24,576t` Prefix Reuse & Memory (`4K / 24K / 32K`)**: restores warm `24,576t` `--prefix-cache` from disk in **`88.51 ms` min** (`277,663.5 tok/s` peak, **`1.71×` faster** than Splash `1.9.1` `151.05 ms` min RAM cache; `156.11 ms` med vs `151.24 ms` med, exact, ANE skipped), while staying **`2.10–6.66 GiB` lighter in `phys_footprint`** (`14.50–14.83 GiB` no-draft, `16.39–16.60 GiB` with draft, **`30–52 MiB` steady RSS** vs Splash `1.9.1` `17.69–18.70 GiB` `int8` / `18.67–23.15 GiB` `q4_gs32_zpf16`, `3.53–4.46 GiB` steady RSS). Prior Climb 8–11 results vs Official Splash `1.9.0`/`1.9.1` are preserved in the hill-climb log and benchmark JSON.

```sh
FIRELANG_ROOT=/path/to/firelang bash scripts/build_glimmer_fire.sh
./build/glimmer/nano-glimmer --model /path/to/Muse-Glimmer-1.5-30B-INT4 \
  --draft /path/to/Muse-Glimmer-1.5-30B-INT4-assistant \
  --ane-cache /tmp/nano-glimmer-ane \
  --prefix-cache /tmp/glimmer-kv-cache \
  --prompt "Write an LRU cache in Python" --max-tokens 128
```

Configure hybrid ANE prefill with `--ane-f <N>` (default `7168`), `--ane-s <N>` (default `0` = auto `512` for `768–1,535t` / `1024` for `>=1,536t`, lazy-skipped `<768t`), `--ane-cache <dir>`, or disable it with `--disable-ane` (pure-GPU `chunk=2048`); pass `--prefix-cache <dir>` for opt-in on-disk KV/draft prefix reuse; DFlash2 tree scoring auto-calibrates by draft group size (`gs=256` -> `92/20`, `BF16→gs=64` -> `100/0`, `inv_temp=0.70`) and can be overridden with `--tree-cal`, `--no-tree-cal`, `--tree-gamma <x100>`, and `--tree-tail <x10>`. See the [hill-climb log](benchmarks/muse-glimmer-1.5-30b-hillclimb.md) and [benchmark JSON](benchmarks/muse-glimmer-1.5-30b-vs-splash-mlx.json).

For a text prompt, the repository includes `tools/chat.py --nano /path/to/nano CHECKPOINT "prompt"`. This adapter uses the checkpoint's chat template and requires Python's `transformers` and `tokenizers` packages.

## NVIDIA CUDA (Linux)

Starting in `v0.3.85`, nanoattention also builds a zero-Python native CUDA executable (`sm_120a` Blackwell default) on Linux while keeping CUDA completely disabled on non-CUDA targets (macOS, iOS, and Linux builds without `nvcc` or with `-Dcuda=false`).

```sh
zig build -Dcuda=true -Dcuda-arch=sm_120a -Doptimize=ReleaseFast
./zig-out/bin/nano run /path/to/Qwen4-35B-A3B-NVFP4 --draft /path/to/Qwen4-35B-A3B-Dflash2 "Write an LRU cache in Python"
```

See the [Qwen4-35B-A3B RTX PRO 6000 benchmark report](https://standardharness.com/research/qwen4-rtx-pro-6000) for throughput, concurrency, and 1M-context QSA results.

## Documentation

- To build the Mac CLI from source, run `zig build nano -Doptimize=ReleaseFast` with Zig 0.17.0, the macOS SDK, Lean/Lake 4.35.0 and Python 3.9+. The executable is `zig-out/bin/nano`.
- [LFM3 command-line guide](docs/CLI.md) and [CodeGraff local provider setup](docs/CODEGRAFF.md)
- [Ideogram 4.6 dev image generation and editing guide](docs/IDEOGRAM.md)
- [Engine design](docs/MEGAKERNEL.md) and [C API for embedding the engine](include/nano.h)
- [Nanbeige4.3-3B benchmarks](benchmarks/nanbeige-hillclimb.md), [Muse-Glimmer-1.5-30B hill-climb log](benchmarks/muse-glimmer-1.5-30b-hillclimb.md) ([raw JSON vs Splash & MLX](benchmarks/muse-glimmer-1.5-30b-vs-splash-mlx.json)), [Inkling evaluation results](benchmarks/inkling-eval-v034.md), [Liquid AI benchmarks](benchmarks/liquid-attention.md), and [Flint benchmarks](benchmarks/README.md)
- [Lean proofs](proofs/README.md) for scheduling, indexing, and kernel launch geometry

To link the engines into a Zig app, the package exports four modules: `parakeet` ([guide](docs/PARAKEET.md)), `cohere` ([guide](docs/COHERE_TRANSCRIBE.md)), `nano` ([guide](docs/API.md)) and `voice`, which tells speakers apart ([guide](docs/VOICE.md)).

To drop on-device Cohere Transcribe 2.0 (Nano & 2B) directly into any iOS 18+ app via Swift Package Manager, add `https://github.com/justrach/nanoattention` and import `CohereASRKit` (`Package.swift` — see [the iOS quickstart](docs/COHERE_TRANSCRIBE.md#ios-plug-and-play-swift-package-manager)).

Original code is [MIT licensed](LICENSE). Adapted components and model weights retain their upstream licenses. See the [third-party notices](THIRD_PARTY_NOTICES.md) and [source provenance](PROVENANCE.md).
