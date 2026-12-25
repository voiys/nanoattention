#!/bin/sh
set -eu

ROOT=$(CDPATH='' cd "$(dirname "$0")/.." && pwd)
FIRELANG_ROOT=${FIRELANG_ROOT:-$HOME/code/firelang}
FIREC=${FIREC:-$FIRELANG_ROOT/.fire-build/firec}
LINK_SH=${LINK_SH:-$FIRELANG_ROOT/bootstrap/link.sh}
OUT_DIR=${OUT_DIR:-$ROOT/build/nemochonk}

[ -x "$FIREC" ] || { echo "Missing firec at $FIREC" >&2; exit 1; }
[ -f "$LINK_SH" ] || { echo "Missing link.sh at $LINK_SH" >&2; exit 1; }
export PATH="$FIRELANG_ROOT/.fire-build:$PATH"
mkdir -p "$OUT_DIR"

echo "[build_nemochonk_fire] 1/4 verifying Firelang kernel contracts..."
"$FIREC" --check < "$ROOT/fire/nc_greedy.fire"
"$FIREC" --check < "$ROOT/fire/nc_mtp_accept.fire"

echo "[build_nemochonk_fire] 2/4 compiling pure Firelang runtime (default checked mode, NO --system)..."
LC_ALL=C sed '/^[[:blank:]]*--/d' \
    "$ROOT/fire/nemochonk/base.fire" \
    "$ROOT/fire/nemochonk/json.fire" \
    "$ROOT/fire/nemochonk/config.fire" \
    "$ROOT/fire/nemochonk/safetensors.fire" \
    "$ROOT/fire/nemochonk/tekken.fire" \
    "$ROOT/fire/nemochonk/engine_load.fire" \
    "$ROOT/fire/nemochonk/engine_step.fire" \
    "$ROOT/fire/nemochonk/mtp.fire" \
    "$ROOT/fire/nemochonk/batch.fire" \
    "$ROOT/fire/nemochonk/main.fire" > "$OUT_DIR/nemochonk_runtime.fire"

SRC_BYTES=$(wc -c < "$OUT_DIR/nemochonk_runtime.fire" | tr -d '[:space:]')
echo "  combined Fire source: ${SRC_BYTES} bytes (limit 1048576)"
if [ "$SRC_BYTES" -gt 1048576 ]; then
    echo "ERROR: combined checked Fire source exceeds 1048576 bytes!" >&2
    exit 1
fi

"$FIREC" < "$OUT_DIR/nemochonk_runtime.fire" > "$OUT_DIR/nemochonk_runtime.o"

echo "[build_nemochonk_fire] 3/4 Metal 3.2 + Metal 4.x shader check..."
if xcrun -sdk macosx --find metal >/dev/null 2>&1; then
    xcrun -sdk macosx metal -std=metal3.2 -Wall -Werror -c "$ROOT/src/nemochonk/nc_kernels_m3.metal" -o "$OUT_DIR/nc_kernels_m3.air"
    xcrun -sdk macosx metal -std=metal4.0 -Wall -Werror -c "$ROOT/src/nemochonk/nc_kernels_m4.metal" -o "$OUT_DIR/nc_kernels_m4.air"
    if printf '' | xcrun -sdk macosx metal -std=metal4.1 -x metal - -c -o /dev/null >/dev/null 2>&1; then
        xcrun -sdk macosx metal -std=metal4.1 -Wall -Werror -c "$ROOT/src/nemochonk/nc_kernels_m4.metal" -o "$OUT_DIR/nc_kernels_m41.air"
    fi
elif [ "${NC_SKIP_AIR:-0}" = "1" ]; then
    echo "  skipping offline .air check (NC_SKIP_AIR=1 on CLT-only host; runtime Metal compile validates shaders)"
else
    echo "ERROR: xcrun metal compiler unavailable on CLT-only host; set NC_SKIP_AIR=1 to skip offline .air check" >&2
    exit 1
fi

echo "[build_nemochonk_fire] 4/4 linking via Firelang checked runtime (0-Python, 0-Zig)..."
/bin/sh "$LINK_SH" program "$OUT_DIR/nemochonk_runtime.o" "$OUT_DIR/nano-nemochonk"

if otool -L "$OUT_DIR/nano-nemochonk" | grep -qiE 'python|torch|zig'; then
    echo "ERROR: forbidden runtime dependency in otool -L!" >&2
    otool -L "$OUT_DIR/nano-nemochonk" >&2
    exit 1
fi
echo "OK: $OUT_DIR/nano-nemochonk (${SRC_BYTES} bytes checked Fire source)"
ls -lh "$OUT_DIR/nano-nemochonk"
otool -L "$OUT_DIR/nano-nemochonk"
