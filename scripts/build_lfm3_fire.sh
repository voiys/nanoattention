#!/bin/sh
set -eu

ROOT=$(CDPATH='' cd "$(dirname "$0")/.." && pwd)
FIRELANG_ROOT=${FIRELANG_ROOT:-$HOME/code/firelang}
FIREC=${FIREC:-$FIRELANG_ROOT/.fire-build/firec}
FIRE_CLI=${FIRE_CLI:-$FIRELANG_ROOT/fire}
LINK_SH=${LINK_SH:-$FIRELANG_ROOT/bootstrap/link.sh}
OUT_DIR=${OUT_DIR:-$ROOT/build/lfm3}

[ -x "$FIREC" ] || { echo "Missing firec at $FIREC" >&2; exit 1; }
[ -x "$FIRE_CLI" ] || { echo "Missing fire CLI at $FIRE_CLI" >&2; exit 1; }
[ -f "$LINK_SH" ] || { echo "Missing link.sh at $LINK_SH" >&2; exit 1; }
export PATH="$FIRELANG_ROOT/.fire-build:$PATH"
mkdir -p "$OUT_DIR"

check_axioms() {
    file="$1"
    label="$2"
    out=$("$FIRE_CLI" axioms "$file")
    echo "$out"
    printf '%s\n' "$out" | grep -q 'mode: checked' || { echo "ERROR: $label not in checked mode!" >&2; exit 1; }
    printf '%s\n' "$out" | grep -q 'proof: verified' || { echo "ERROR: $label proof not verified!" >&2; exit 1; }
    printf '%s\n' "$out" | grep -q 'non_standard_symbols: none' || { echo "ERROR: $label has non-standard symbols!" >&2; exit 1; }
}

echo "[build_lfm3_fire] 1/4 assembling checked FireLang sources (NO --system)..."
HAS_DFLASH=0
if [ -f "$ROOT/fire/lfm3/dflash2.fire" ]; then
    HAS_DFLASH=1
fi
HAS_VISION=0
if [ -f "$ROOT/fire/lfm3/vision_main.fire" ]; then
    HAS_VISION=1
fi

set -- \
    "$ROOT/fire/lfm3/base.fire" \
    "$ROOT/fire/lfm3/json.fire" \
    "$ROOT/fire/lfm3/safetensors.fire" \
    "$ROOT/fire/lfm3/config.fire" \
    "$ROOT/fire/lfm3/tokenizer.fire" \
    "$ROOT/fire/lfm3/engine_load.fire" \
    "$ROOT/fire/lfm3/engine_step.fire"
if [ "$HAS_DFLASH" -eq 1 ]; then
    set -- "$@" "$ROOT/fire/lfm3/dflash2.fire"
fi
set -- "$@" \
    "$ROOT/fire/lfm3/batch.fire" \
    "$ROOT/fire/lfm3/main.fire"

LC_ALL=C sed '/^[[:blank:]]*--/d' "$@" > "$OUT_DIR/lfm3_runtime.fire"
LM_BYTES=$(wc -c < "$OUT_DIR/lfm3_runtime.fire" | tr -d '[:space:]')
echo "  nano-lfm3 source: ${LM_BYTES} bytes (limit 1048576)"
if [ "$LM_BYTES" -gt 1048576 ]; then
    echo "ERROR: lfm3_runtime.fire exceeds 1048576 bytes!" >&2
    exit 1
fi

if [ "$HAS_VISION" -eq 1 ]; then
    LC_ALL=C sed '/^[[:blank:]]*--/d' \
        "$ROOT/fire/lfm3/base.fire" \
        "$ROOT/fire/lfm3/json.fire" \
        "$ROOT/fire/lfm3/safetensors.fire" \
        "$ROOT/fire/lfm3/vision_main.fire" > "$OUT_DIR/lfm3_vision.fire"
    VIS_BYTES=$(wc -c < "$OUT_DIR/lfm3_vision.fire" | tr -d '[:space:]')
    echo "  nano-lfm3-vision source: ${VIS_BYTES} bytes (limit 1048576)"
    if [ "$VIS_BYTES" -gt 1048576 ]; then
        echo "ERROR: lfm3_vision.fire exceeds 1048576 bytes!" >&2
        exit 1
    fi
fi

echo "[build_lfm3_fire] 2/4 verifying proofs & compiling (default checked mode)..."
check_axioms "$OUT_DIR/lfm3_runtime.fire" "nano-lfm3"
"$FIREC" < "$OUT_DIR/lfm3_runtime.fire" > "$OUT_DIR/lfm3_runtime.o"
if [ "$HAS_VISION" -eq 1 ]; then
    check_axioms "$OUT_DIR/lfm3_vision.fire" "nano-lfm3-vision"
    "$FIREC" < "$OUT_DIR/lfm3_vision.fire" > "$OUT_DIR/lfm3_vision.o"
fi

echo "[build_lfm3_fire] 3/4 Metal 3.2 + Metal 4.x shader check..."
if xcrun -sdk macosx --find metal >/dev/null 2>&1; then
    xcrun -sdk macosx metal -std=metal3.2 -Wall -Werror -c "$ROOT/src/lfm3/lfm3_kernels_m3.metal" -o "$OUT_DIR/lfm3_kernels_m3.air"
    xcrun -sdk macosx metal -std=metal4.0 -Wall -Werror -c "$ROOT/src/lfm3/lfm3_kernels_m4.metal" -o "$OUT_DIR/lfm3_kernels_m4.air"
    if [ -f "$ROOT/src/lfm3/lfm3_vision.metal" ]; then
        xcrun -sdk macosx metal -std=metal3.2 -Wall -Werror -c "$ROOT/src/lfm3/lfm3_vision.metal" -o "$OUT_DIR/lfm3_vision.air"
    fi
    if [ -f "$ROOT/src/lfm3/lfm3_vision_m4.metal" ]; then
        xcrun -sdk macosx metal -std=metal4.0 -Wall -Werror -c "$ROOT/src/lfm3/lfm3_vision_m4.metal" -o "$OUT_DIR/lfm3_vision_m4.air"
    fi
    if printf '' | xcrun -sdk macosx metal -std=metal4.1 -x metal - -c -o /dev/null >/dev/null 2>&1; then
        xcrun -sdk macosx metal -std=metal4.1 -Wall -Werror -c "$ROOT/src/lfm3/lfm3_kernels_m4.metal" -o "$OUT_DIR/lfm3_kernels_m41.air"
        if [ -f "$ROOT/src/lfm3/lfm3_vision_m4.metal" ]; then
            xcrun -sdk macosx metal -std=metal4.1 -Wall -Werror -c "$ROOT/src/lfm3/lfm3_vision_m4.metal" -o "$OUT_DIR/lfm3_vision_m41.air"
        fi
    fi
elif [ "${LFM_SKIP_AIR:-0}" = "1" ]; then
    echo "  skipping offline .air check (LFM_SKIP_AIR=1 on CLT-only host; runtime Metal compile validates shaders)"
else
    echo "ERROR: xcrun metal compiler unavailable; set LFM_SKIP_AIR=1 to skip offline .air check" >&2
    exit 1
fi

echo "[build_lfm3_fire] 4/4 linking checked binaries (0-Python, 0-Zig, 0-Torch)..."
/bin/sh "$LINK_SH" program "$OUT_DIR/lfm3_runtime.o" "$OUT_DIR/nano-lfm3"
if otool -L "$OUT_DIR/nano-lfm3" | grep -qiE 'python|torch|zig'; then
    echo "ERROR: forbidden runtime dependency in $OUT_DIR/nano-lfm3!" >&2
    otool -L "$OUT_DIR/nano-lfm3" >&2
    exit 1
fi

if [ "$HAS_VISION" -eq 1 ]; then
    /bin/sh "$LINK_SH" program "$OUT_DIR/lfm3_vision.o" "$OUT_DIR/nano-lfm3-vision"
    if otool -L "$OUT_DIR/nano-lfm3-vision" | grep -qiE 'python|torch|zig'; then
        echo "ERROR: forbidden runtime dependency in $OUT_DIR/nano-lfm3-vision!" >&2
        otool -L "$OUT_DIR/nano-lfm3-vision" >&2
        exit 1
    fi
    echo "OK: $OUT_DIR/nano-lfm3 (${LM_BYTES} B), $OUT_DIR/nano-lfm3-vision (${VIS_BYTES} B)"
    ls -lh "$OUT_DIR/nano-lfm3" "$OUT_DIR/nano-lfm3-vision"
    otool -L "$OUT_DIR/nano-lfm3" "$OUT_DIR/nano-lfm3-vision"
else
    echo "OK: $OUT_DIR/nano-lfm3 (${LM_BYTES} B)"
    ls -lh "$OUT_DIR/nano-lfm3"
    otool -L "$OUT_DIR/nano-lfm3"
fi
