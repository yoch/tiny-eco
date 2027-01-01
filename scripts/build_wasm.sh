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

# Build full WASM SIMD128 prefix-beam + trie + WordContext + Head decoder
BEAM_SRC="$ROOT/js/beam_decoder.c"
BEAM_OUT="$OUT_DIR/beam_decoder.wasm"
if [ -f "$BEAM_SRC" ]; then
  BEAM_EXPORTS=(
    abi_version
    wasm_alloc
    wasm_heap_bytes
    init_head
    init_head_k4
    set_penalty
    init_pieces
    init_wordlist
    init_context
    ensure_io_capacity
    logits_ptr
    rows_ptr
    e_ptr
    picks_ptr
    d_in_ptr
    all_z_ptr
    score_all_vocab
    out_toks_ptr
    out_toks_len
    nbest_count
    nbest_tok_off_ptr
    nbest_tok_len_ptr
    nbest_score_ptr
    nbest_log_ac_ptr
    nbest_ctx_rank_ptr
    nbest_units_ptr
    nbest_words_ptr
    nbest_off_ptr
    ctx_cache_hits
    ctx_cache_misses
    decode_context
  )
  BEAM_LD_ARGS=()
  for fn in "${BEAM_EXPORTS[@]}"; do
    BEAM_LD_ARGS+=("--export=$fn")
  done
  "$CLANG" \
    --target=wasm32 \
    -msimd128 \
    -O3 \
    -ffp-contract=off \
    -fno-fast-math \
    -c "$BEAM_SRC" -o "$TMP_DIR/beam_decoder.o"
  "$WASM_LD" \
    --no-entry \
    --export-memory \
    --strip-all \
    "${BEAM_LD_ARGS[@]}" \
    "$TMP_DIR/beam_decoder.o" -o "$BEAM_OUT"
  echo "Built $BEAM_OUT ($(wc -c < "$BEAM_OUT" | tr -d ' ') bytes)"
fi

# Build WASM SIMD128 Cloze Homophone Bi-GRU kernel (GRU trie step + ctx MLP + 128-anchor scoring)
BIGRU_SRC="$ROOT/js/homophone_bigru.c"
BIGRU_OUT="$OUT_DIR/homophone_bigru.wasm"
if [ -f "$BIGRU_SRC" ]; then
  BIGRU_EXPORTS=(
    abi_version
    wasm_alloc
    wasm_heap_bytes
    init_model
    ptr_fwd_wih0
    ptr_fwd_whh0
    ptr_fwd_bih0
    ptr_fwd_bhh0
    ptr_fwd_wih1
    ptr_fwd_whh1
    ptr_fwd_bih1
    ptr_fwd_bhh1
    ptr_bwd_wih0
    ptr_bwd_whh0
    ptr_bwd_bih0
    ptr_bwd_bhh0
    ptr_bwd_wih1
    ptr_bwd_whh1
    ptr_bwd_bih1
    ptr_bwd_bhh1
    ptr_fc1_w
    ptr_fc1_b
    ptr_fc2_w
    ptr_fc2_b
    ptr_anc_w
    ptr_anc_b
    ptr_x
    ptr_f_slots
    ptr_b_slots
    ptr_own_vec
    ptr_own_bias
    ptr_q_out
    get_max_nodes
    get_max_len
    trie_step
    ctx_and_anchors
  )
  BIGRU_LD_ARGS=()
  for fn in "${BIGRU_EXPORTS[@]}"; do
    BIGRU_LD_ARGS+=("--export=$fn")
  done
  "$CLANG" \
    --target=wasm32 \
    -msimd128 \
    -O3 \
    -ffp-contract=off \
    -fno-fast-math \
    -c "$BIGRU_SRC" -o "$TMP_DIR/homophone_bigru.o"
  "$WASM_LD" \
    --no-entry \
    --export-memory \
    --strip-all \
    "${BIGRU_LD_ARGS[@]}" \
    "$TMP_DIR/homophone_bigru.o" -o "$BIGRU_OUT"
  echo "Built $BIGRU_OUT ($(wc -c < "$BIGRU_OUT" | tr -d ' ') bytes)"
fi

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
