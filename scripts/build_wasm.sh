#!/usr/bin/env bash
# Reproducible build for WASM SIMD128 head projection kernels (V=256 and V=384).
# Requires an LLVM clang supporting --target=wasm32 and wasm-ld (from Homebrew llvm/lld or rustup).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/js/head_projection.c"
OUT_DIR="$ROOT/js"

# Locate clang with wasm32 support (Apple Xcode clang lacks wasm32 backend).
CLANG="${WASM_CLANG:-}"
if [ -z "$CLANG" ]; then
  for cand in /opt/homebrew/opt/llvm/bin/clang /usr/local/opt/llvm/bin/clang "$(command -v clang || true)"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
      if "$cand" --target=wasm32 -msimd128 -x c -c -o /dev/null /dev/null 2>/dev/null; then
        CLANG="$cand"
        break
      fi
    fi
  done
fi
if [ -z "$CLANG" ]; then
  echo "ERROR: No clang with wasm32 + simd128 support found (install Homebrew llvm or set WASM_CLANG)." >&2
  exit 2
fi

# Locate wasm-ld.
WASM_LD="${WASM_LD:-}"
if [ -z "$WASM_LD" ]; then
  for cand in \
    "$(command -v wasm-ld || true)" \
    /opt/homebrew/opt/lld/bin/wasm-ld \
    /opt/homebrew/opt/llvm/bin/wasm-ld \
    /usr/local/opt/lld/bin/wasm-ld \
    "$HOME"/.rustup/toolchains/*/lib/rustlib/*/bin/gcc-ld/wasm-ld; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
      WASM_LD="$cand"
      break
    fi
  done
fi
if [ -z "$WASM_LD" ]; then
  echo "ERROR: wasm-ld not found (install Homebrew lld or set WASM_LD)." >&2
  exit 2
fi

EXPORTS=(
  abi_version
  row_size
  hidden_size
  vocab_size
  shortlist_cap
  enc_ptr
  bias_ptr
  out_ptr
  projected_ptr
  logits_ptr
  acoustic_ptr
  hidden_ptr
  ids_ptr
  acoustic_projection
  gather
  piece_projection
)

LD_EXPORT_ARGS=()
for fn in "${EXPORTS[@]}"; do
  LD_EXPORT_ARGS+=("--export=$fn")
done

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

build_one() {
  local V="$1"
  local K="${2:-16}"
  local obj="$TMP_DIR/head_projection_${V}.o"
  local out="$OUT_DIR/head_projection_${V}.wasm"

  "$CLANG" \
    --target=wasm32 \
    -msimd128 \
    -O3 \
    -ffp-contract=off \
    -fno-fast-math \
    -DHEAD_D=160 \
    -DHEAD_J=192 \
    -DHEAD_V="$V" \
    -DHEAD_K="$K" \
    -c "$SRC" -o "$obj"

  "$WASM_LD" \
    --no-entry \
    --export-memory \
    --strip-all \
    "${LD_EXPORT_ARGS[@]}" \
    "$obj" -o "$out"

  echo "Built $out ($(wc -c < "$out" | tr -d ' ') bytes)"
}

build_one 256 16
build_one 384 16
cp "$OUT_DIR/head_projection_256.wasm" "$OUT_DIR/head_projection.wasm"

CLANG_VER="$("$CLANG" --version | head -n 1)"
LD_VER="$("$WASM_LD" --version | head -n 1)"

python3 - "$OUT_DIR" "$CLANG_VER" "$LD_VER" <<'PY'
import hashlib, json, pathlib, sys
out_dir = pathlib.Path(sys.argv[1])
clang_ver, ld_ver = sys.argv[2], sys.argv[3]
modules = {}
for v in (256, 384):
    p = out_dir / f"head_projection_{v}.wasm"
    b = p.read_bytes()
    modules[str(v)] = {
        "file": p.name,
        "abi_version": 2,
        "D": 160,
        "J": 192,
        "V": v,
        "K": 16,
        "bytes": len(b),
        "sha256": hashlib.sha256(b).hexdigest(),
    }
manifest = {
    "schema": "wasm-simd-manifest-v1",
    "compiler": clang_ver,
    "linker": ld_ver,
    "flags": "--target=wasm32 -msimd128 -O3 -ffp-contract=off -fno-fast-math",
    "modules": modules,
}
(out_dir / "head_projection.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(json.dumps(manifest, indent=2))
PY
