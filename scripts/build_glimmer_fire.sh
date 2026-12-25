#!/bin/sh
set -eu

ROOT=$(CDPATH='' cd "$(dirname "$0")/.." && pwd)
FIRELANG_ROOT=${FIRELANG_ROOT:-$HOME/firelang}
FIREC=${FIREC:-$FIRELANG_ROOT/.fire-build/firec}
LINK_SH=${LINK_SH:-$FIRELANG_ROOT/bootstrap/link.sh}
OUT_DIR=${OUT_DIR:-$ROOT/build/glimmer}

[ -x "$FIREC" ] || { echo "Missing firec at $FIREC" >&2; exit 1; }
[ -f "$LINK_SH" ] || { echo "Missing link.sh at $LINK_SH" >&2; exit 1; }
mkdir -p "$OUT_DIR"

echo "[build_glimmer_fire] 1/4 verifying Firelang kernel contracts..."
"$FIREC" --check < "$ROOT/fire/mg_greedy.fire"
"$FIREC" --check < "$ROOT/fire/mg_tree_accept.fire"

echo "[build_glimmer_fire] 2/4 compiling pure Firelang runtime (default checked mode, NO --system)..."
LC_ALL=C sed '/^[[:blank:]]*--/d' \
    "$ROOT/fire/glimmer/base.fire" \
    "$ROOT/fire/glimmer/json.fire" \
    "$ROOT/fire/glimmer/config.fire" \
    "$ROOT/fire/glimmer/safetensors.fire" \
    "$ROOT/fire/glimmer/tokenizer.fire" \
    "$ROOT/fire/glimmer/engine_load.fire" \
    "$ROOT/fire/glimmer/engine_step.fire" \
    "$ROOT/fire/glimmer/dflash.fire" \
    "$ROOT/fire/glimmer/prefix_cache.fire" \
    "$ROOT/fire/glimmer/ane_ffn.fire" \
    "$ROOT/fire/glimmer/main.fire" > "$OUT_DIR/glimmer_runtime.fire"

SRC_BYTES=$(wc -c < "$OUT_DIR/glimmer_runtime.fire" | tr -d '[:space:]')
echo "  combined Fire source: ${SRC_BYTES} bytes (limit 524288)"
if [ "$SRC_BYTES" -gt 524288 ]; then
    echo "ERROR: combined checked Fire source exceeds 524288 bytes!" >&2
    exit 1
fi

"$FIREC" < "$OUT_DIR/glimmer_runtime.fire" > "$OUT_DIR/glimmer_runtime.o"

LC_ALL=C sed '/^[[:blank:]]*--/d' \
    "$ROOT/fire/glimmer/base.fire" \
    "$ROOT/fire/glimmer/json.fire" \
    "$ROOT/fire/glimmer/vision_main.fire" > "$OUT_DIR/glimmer_vision.fire"

VIS_BYTES=$(wc -c < "$OUT_DIR/glimmer_vision.fire" | tr -d '[:space:]')
echo "  combined Vision Fire source: ${VIS_BYTES} bytes (limit 524288)"
if [ "$VIS_BYTES" -gt 524288 ]; then
    echo "ERROR: combined checked Vision Fire source exceeds 524288 bytes!" >&2
    exit 1
fi

"$FIREC" < "$OUT_DIR/glimmer_vision.fire" > "$OUT_DIR/glimmer_vision.o"

if [ "${GLIMMER_SKIP_AIR:-0}" = "1" ]; then
    echo "[build_glimmer_fire] 3/4 skipping offline .metallib compilation (GLIMMER_SKIP_AIR=1; Metal runtime compiles .metal JIT)"
else
    echo "[build_glimmer_fire] 3/4 Metal 3.2 + Metal 4.0 shader compilation (-O2 -Wall -Werror)..."
    xcrun -sdk macosx metal -std=metal3.2 -O2 -Wall -Werror -c "$ROOT/src/glimmer/mg_kernels_m3.metal" -o "$OUT_DIR/mg_kernels_m3.air"
    xcrun -sdk macosx metallib "$OUT_DIR/mg_kernels_m3.air" -o "$OUT_DIR/mg_kernels_m3.metallib"
    xcrun -sdk macosx metal -std=metal4.0 -O2 -Wall -Werror -c "$ROOT/src/glimmer/mg_kernels_m4.metal" -o "$OUT_DIR/mg_kernels_m4.air"
    xcrun -sdk macosx metallib "$OUT_DIR/mg_kernels_m4.air" -o "$OUT_DIR/mg_kernels_m4.metallib"
    xcrun -sdk macosx metal -std=metal3.2 -O2 -Wall -Werror -c "$ROOT/src/glimmer/gl_vision.metal" -o "$OUT_DIR/gl_vision.air"
    xcrun -sdk macosx metallib "$OUT_DIR/gl_vision.air" -o "$OUT_DIR/gl_vision.metallib"
    xcrun -sdk macosx metal -std=metal4.0 -O2 -Wall -Werror -c "$ROOT/src/glimmer/gl_vision_m4.metal" -o "$OUT_DIR/gl_vision_m4.air"
    xcrun -sdk macosx metallib "$OUT_DIR/gl_vision_m4.air" -o "$OUT_DIR/gl_vision_m4.metallib"
fi

echo "[build_glimmer_fire] 4/4 linking via Firelang checked runtime (0-Python, 0-Zig, 0-PyTorch)..."
/bin/sh "$LINK_SH" program "$OUT_DIR/glimmer_runtime.o" "$OUT_DIR/nano-glimmer"
/bin/sh "$LINK_SH" program "$OUT_DIR/glimmer_vision.o" "$OUT_DIR/nano-glimmer-vision"

if otool -L "$OUT_DIR/nano-glimmer" "$OUT_DIR/nano-glimmer-vision" | grep -qiE 'python|torch|zig'; then
    echo "ERROR: forbidden runtime dependency in otool -L!" >&2
    otool -L "$OUT_DIR/nano-glimmer" "$OUT_DIR/nano-glimmer-vision" >&2
    exit 1
fi

echo "OK: $OUT_DIR/nano-glimmer (${SRC_BYTES} B) + $OUT_DIR/nano-glimmer-vision (${VIS_BYTES} B)"
ls -lh "$OUT_DIR/nano-glimmer" "$OUT_DIR/nano-glimmer-vision"
otool -L "$OUT_DIR/nano-glimmer" "$OUT_DIR/nano-glimmer-vision"
