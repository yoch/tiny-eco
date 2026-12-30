// Zero-dependency WASM SIMD128 full prefix-beam + WordList trie + WordContext (ECOCTX01) + Head decoder.
// Keeps JS LivePrefixReader/FilePrefixHead as parity reference while eliminating per-frame JS<->WASM crossings,
// Map/Set/string allocations, NFC normalization in hot loops, and shortlist_overflow fallbacks.
#include <stdint.h>
#include <stddef.h>
#include <wasm_simd128.h>

#define BEAM_DECODER_ABI_VERSION 1
#define MAX_V 512
#define MAX_SHORTLIST 256
#define MAX_BEAM 128
#define MAX_K 4
#define CTX_CACHE_BITS 13
#define CTX_CACHE_SIZE (1u << CTX_CACHE_BITS)  // 8192 slots (~6 MiB hard cap at J=192)
#define NEXT_HT_BITS 14
#define NEXT_HT_SIZE (1u << NEXT_HT_BITS)      // 16384 slots (handles beam<=128, shortlist<=32 cleanly)
#define CONTEXT_ID_ABSENT 65535u
#define LONG_WORD_LEN 6.0

// Bump allocator over growable WASM linear memory (pages of 64 KiB).
extern unsigned char __heap_base;
static uint32_t g_heap_top = 0;

static void ensure_heap_init(void) {
  if (g_heap_top == 0) {
    uint32_t base = (uint32_t)(uintptr_t)&__heap_base;
    g_heap_top = (base + 15u) & ~15u;
  }
}

uint32_t wasm_alloc(uint32_t bytes) {
  ensure_heap_init();
  uint32_t aligned = (bytes + 15u) & ~15u;
  uint32_t ptr = g_heap_top;
  uint32_t end = ptr + aligned;
  if (end < ptr) return 0;  // overflow guard
  uint32_t cur_pages = (uint32_t)__builtin_wasm_memory_size(0);
  uint32_t cur_bytes = cur_pages << 16;
  if (end > cur_bytes) {
    uint32_t need_pages = ((end - cur_bytes) + 65535u) >> 16;
    if (__builtin_wasm_memory_grow(0, (int)need_pages) < 0) return 0;
  }
  g_heap_top = end;
  return ptr;
}

uint32_t wasm_heap_bytes(void) {
  ensure_heap_init();
  return g_heap_top;
}

uint32_t abi_version(void) { return BEAM_DECODER_ABI_VERSION; }

// ---- Accurate freestanding math (IEEE-754 double exp/log + SIMD f32x4 tanh) ----

static inline double exp_d(double x) {
  if (x <= -709.0) return 0.0;
  if (x >= 709.0) return 1e308;
  // Cody-Waite reduction: x = k * ln(2) + r, |r| <= ln(2)/2
  int32_t k = (int32_t)(x * 1.44269504088896340736 + (x >= 0.0 ? 0.5 : -0.5));
  double kf = (double)k;
  double r = (x - kf * 0.69314718036912381649) - kf * 1.90821492927058770002e-10;
  double p = 1.0 + r * (1.0 + r * (0.5 + r * (0.16666666666666665741
           + r * (0.04166666666666666435 + r * (0.00833333333333333322
           + r * (0.00138888888888888894 + r * (0.00019841269841269841
           + r * (0.00002480158730158730 + r * 0.00000275573192239859))))))));
  union { uint64_t u; double d; } scale;
  if (k < -1022) {
    // Subnormal range
    scale.u = (uint64_t)(k + 1023 + 54) << 52;
    return (p * scale.d) * 5.5511151231257827e-17;  // 2^-54
  }
  scale.u = (uint64_t)(k + 1023) << 52;
  return p * scale.d;
}

static inline double log_d(double x) {
  if (x <= 0.0) return -1.0 / 0.0;
  union { double d; uint64_t u; } v;
  v.d = x;
  int32_t e = (int32_t)((v.u >> 52) & 0x7FFu) - 1023;
  v.u = (v.u & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL;
  double m = v.d;
  if (m > 1.4142135623730951) {
    m *= 0.5;
    e += 1;
  }
  double u = (m - 1.0) / (m + 1.0);
  double u2 = u * u;
  double poly = 2.0 * u * (1.0 + u2 * (0.33333333333333331483
              + u2 * (0.20000000000000001110 + u2 * (0.14285714285714284921
              + u2 * (0.11111111111111110494 + u2 * (0.09090909090909091161
              + u2 * 0.07692307692307692735))))));
  return (double)e * 0.69314718055994530942 + poly;
}

// Fast exact-to-f32 SIMD tanh: sign(x) * (1 - exp(-2|x|)) / (1 + exp(-2|x|))
static inline v128_t exp_neg_f32x4(v128_t x) {
  // x <= 0; clamp to [-87, 0]
  const v128_t vmin = wasm_f32x4_splat(-87.0f);
  x = wasm_f32x4_pmax(x, vmin);
  const v128_t inv_ln2 = wasm_f32x4_splat(1.4426950408889634f);
  const v128_t ln2_hi = wasm_f32x4_splat(0.693145751953125f);
  const v128_t ln2_lo = wasm_f32x4_splat(1.428606765330187e-6f);
  v128_t kf = wasm_f32x4_nearest(wasm_f32x4_mul(x, inv_ln2));
  v128_t r = wasm_f32x4_sub(wasm_f32x4_sub(x, wasm_f32x4_mul(kf, ln2_hi)), wasm_f32x4_mul(kf, ln2_lo));
  // Degree-5 minimax/Taylor on |r| <= 0.3466
  v128_t p = wasm_f32x4_splat(0.0083333338f);
  p = wasm_f32x4_add(wasm_f32x4_splat(0.0416666679f), wasm_f32x4_mul(p, r));
  p = wasm_f32x4_add(wasm_f32x4_splat(0.1666666716f), wasm_f32x4_mul(p, r));
  p = wasm_f32x4_add(wasm_f32x4_splat(0.5f), wasm_f32x4_mul(p, r));
  p = wasm_f32x4_add(wasm_f32x4_splat(1.0f), wasm_f32x4_mul(p, r));
  p = wasm_f32x4_add(wasm_f32x4_splat(1.0f), wasm_f32x4_mul(p, r));
  v128_t ki = wasm_i32x4_trunc_sat_f32x4(kf);
  v128_t exp_bits = wasm_i32x4_shl(wasm_i32x4_add(ki, wasm_i32x4_splat(127)), 23);
  return wasm_f32x4_mul(p, exp_bits);
}

static inline v128_t tanh_f32x4(v128_t x) {
  const v128_t sign_mask = wasm_i32x4_splat((int32_t)0x80000000u);
  v128_t sign = wasm_v128_and(x, sign_mask);
  v128_t ax = wasm_f32x4_abs(x);
  v128_t neg2ax = wasm_f32x4_mul(ax, wasm_f32x4_splat(-2.0f));
  v128_t e = exp_neg_f32x4(neg2ax);
  const v128_t one = wasm_f32x4_splat(1.0f);
  v128_t num = wasm_f32x4_sub(one, e);
  v128_t den = wasm_f32x4_add(one, e);
  v128_t y = wasm_f32x4_div(num, den);
  return wasm_v128_or(y, sign);
}

// ---- Model state ----

// Head config & weights (all f32, wo & bo already scaled by 0.5 for calibrated reader)
static int32_t g_head_mode = 0;  // 0 = conv k=2 Head, 1 = cache-free factorized k=4 Head
static int32_t g_D = 160, g_J = 192, g_V = 256, g_P = 128, g_K = 2, g_groups = 32, g_per = 4;
static float g_penalty = 0.75f;
static float *g_we_T = NULL;  // [D * J] transposed for SIMD inner loop
static float *g_be = NULL;    // [J]
static float *g_wo = NULL;    // [V * J]
static float *g_bo = NULL;    // [V]
static float *g_fl = NULL;    // [2 * J]
static float *g_emb = NULL;   // [V * P]
static float *g_wc = NULL;    // [P * per * K]
static float *g_bc = NULL;    // [P]
static float *g_wd = NULL;    // [J * P]
static float *g_bd = NULL;    // [J]
// Cache-free FactorizedHead (k=4): tables[0..3] each [V * J] + dec_bias [J]
static float *g_k4_dec_bias = NULL;  // [J]
static float *g_k4_tables[4] = {NULL, NULL, NULL, NULL};
static float g_d_k4[256] __attribute__((aligned(16)));

// Bounded integer-keyed head context cache (8192 direct-mapped slots, ~6 MiB max at J=192)
static uint32_t *g_ctx_keys = NULL;   // [CTX_CACHE_SIZE]
static float *g_ctx_vecs = NULL;      // [CTX_CACHE_SIZE * J]
static uint32_t g_ctx_cache_hits = 0;
static uint32_t g_ctx_cache_misses = 0;

// Piece metadata
static uint8_t *g_piece_starts = NULL;     // [V]
static uint8_t *g_piece_len = NULL;        // [V]
static uint16_t *g_piece_code_off = NULL;  // [V]
static uint16_t *g_piece_codes = NULL;     // flat UTF-16 NFC code units

// WordList trie (compact: 13 bytes/node)
static int32_t g_wl_size = 0;
static uint16_t *g_wl_code = NULL;
static int32_t *g_wl_first = NULL;
static int32_t *g_wl_next = NULL;
static uint8_t *g_wl_listed = NULL;
static uint16_t *g_wl_ctx_id = NULL;

// WordContext ECOCTX01 (zero-copy over raw context.bin bytes)
static int32_t g_wc_loaded = 0;
static uint32_t g_wc_words = 0, g_wc_pairs = 0, g_wc_leaves = 0, g_wc_triples = 0;
static int32_t g_wc_bos = -1;
static uint32_t g_wc_scale = 1;
static int32_t g_wc_bias = 0;
static const uint32_t *g_wc_pair_first = NULL;
static const uint32_t *g_wc_leaf_first = NULL;
static const uint8_t  *g_wc_word_back = NULL;
static const uint16_t *g_wc_pair_word = NULL;
static const uint8_t  *g_wc_pair_score = NULL;
static const uint8_t  *g_wc_pair_back = NULL;
static const uint32_t *g_wc_triple_first = NULL;
static const uint16_t *g_wc_leaf_word = NULL;
static const uint8_t  *g_wc_leaf_score = NULL;
static const uint16_t *g_wc_triple_word = NULL;
static const uint8_t  *g_wc_triple_score = NULL;

// Context scoring parameters
static double g_ctx_unit = 0.0;
static double g_ctx_word_cost = -0.5;
static double g_ctx_unlisted = -5.0;
static double g_ctx_partial = -5.0;

// Dynamic per-utterance input/scratch buffers (rewound cleanly from g_scratch_base on resize: 0 leaked bytes)
static uint32_t g_scratch_base = 0;
static int32_t g_max_steps = 0;
static float *g_logits_buf = NULL;      // [max_steps * V]
static float *g_rows_buf = NULL;        // [max_steps * D]
static float *g_e_buf = NULL;           // [max_steps * J]
static int32_t *g_picks_out = NULL;     // [max_steps]
static float g_d_in[256];
static double g_all_z[MAX_V];

// Prefix tree arena (reset in O(1) each decode)
typedef struct {
  int32_t parent;
  int32_t child_head;
  int32_t next_sibling;
  int32_t trie_node;
  int32_t units;
  int32_t count;
  int32_t off;
  int32_t tw;
  int32_t tp;
  int32_t done_units;
  int32_t done_count;
  int32_t done_off;
  int32_t done_tw;
  int32_t done_tp;
  double rank;
  uint16_t id;
  uint16_t last0;
  uint16_t open_len;
  uint8_t has_done;
  uint8_t has_rank;
} PrefixNode;

typedef struct {
  int32_t prefix;
  double mass0, mass1;
  double best0, best1;
  int32_t trace0, trace1;
  double total;
  double key;
} BeamState;

typedef struct {
  int32_t prev;
  uint16_t id;
  uint16_t _pad;
} TraceNode;

static PrefixNode *g_prefixes = NULL;
static int32_t g_prefix_cap = 0;
static int32_t g_prefix_len = 0;

static TraceNode *g_traces = NULL;
static int32_t g_trace_cap = 0;
static int32_t g_trace_len = 0;

// Hash table for frame's next states (key = prefix index, cleared via generation counter)
static int32_t g_ht_key[NEXT_HT_SIZE];
static uint32_t g_ht_gen[NEXT_HT_SIZE];
static int32_t g_ht_val[NEXT_HT_SIZE];
static uint32_t g_cur_gen = 1;

static BeamState g_cands[NEXT_HT_SIZE];
static int32_t g_cand_idx[NEXT_HT_SIZE];
static int32_t g_cand_idx_tmp[NEXT_HT_SIZE];
static BeamState g_beam[MAX_BEAM];

// Scratch buffers for head projection & probabilities
static float g_hidden[256];
static float g_short_wo[MAX_SHORTLIST * 256];  // row-major [shortlist_idx][J] (contiguous for dot product!)
static double g_scores[MAX_SHORTLIST];
static double g_probs[MAX_SHORTLIST];
static int32_t g_short_ids[MAX_SHORTLIST];
static uint32_t g_short_seen[MAX_V];
static uint32_t g_short_stamp = 1;

// Output buffers for winning piece IDs and N-best
#define MAX_OUT_TOKS 65536
static int32_t g_out_toks[MAX_OUT_TOKS];
static int32_t g_out_len = 0;
static int32_t g_nbest_count = 0;
static int32_t g_nbest_tok_off[MAX_BEAM];
static int32_t g_nbest_tok_len[MAX_BEAM];
static double g_nbest_score[MAX_BEAM];
static double g_nbest_log_ac[MAX_BEAM];
static double g_nbest_ctx_rank[MAX_BEAM];
static int32_t g_nbest_units[MAX_BEAM];
static int32_t g_nbest_words[MAX_BEAM];
static int32_t g_nbest_off[MAX_BEAM];

// ---- Init exports ----

int32_t init_head(
    int32_t D, int32_t J, int32_t V, int32_t P, int32_t K, int32_t groups, float penalty,
    uint32_t we_T_ptr, uint32_t be_ptr, uint32_t wo_ptr, uint32_t bo_ptr, uint32_t fl_ptr,
    uint32_t emb_ptr, uint32_t wc_ptr, uint32_t bc_ptr, uint32_t wd_ptr, uint32_t bd_ptr) {
  if (V > MAX_V || K != 2 || (J & 3) != 0 || (P & 3) != 0 || J > 256 || P > 256) return -1;
  g_D = D; g_J = J; g_V = V; g_P = P; g_K = K; g_groups = groups; g_per = P / groups;
  g_penalty = penalty;
  g_we_T = (float *)(uintptr_t)we_T_ptr;
  g_be = (float *)(uintptr_t)be_ptr;
  g_wo = (float *)(uintptr_t)wo_ptr;
  g_bo = (float *)(uintptr_t)bo_ptr;
  g_fl = (float *)(uintptr_t)fl_ptr;
  g_emb = (float *)(uintptr_t)emb_ptr;
  g_wc = (float *)(uintptr_t)wc_ptr;
  g_bc = (float *)(uintptr_t)bc_ptr;
  g_head_mode = 0;
  g_wd = (float *)(uintptr_t)wd_ptr;
  g_bd = (float *)(uintptr_t)bd_ptr;

  if (!g_ctx_keys) {
    g_ctx_keys = (uint32_t *)(uintptr_t)wasm_alloc(CTX_CACHE_SIZE * sizeof(uint32_t));
    g_ctx_vecs = (float *)(uintptr_t)wasm_alloc(CTX_CACHE_SIZE * (uint32_t)J * sizeof(float));
    if (!g_ctx_keys || !g_ctx_vecs) return -2;
  }
  for (uint32_t i = 0; i < CTX_CACHE_SIZE; ++i) g_ctx_keys[i] = 0xFFFFFFFFu;
  g_ctx_cache_hits = 0;
  g_ctx_cache_misses = 0;
  return 0;
}

int32_t init_head_k4(
    int32_t D, int32_t J, int32_t V, float penalty,
    uint32_t we_T_ptr, uint32_t be_ptr, uint32_t wo_ptr, uint32_t bo_ptr, uint32_t fl_ptr,
    uint32_t dec_bias_ptr, uint32_t t0_ptr, uint32_t t1_ptr, uint32_t t2_ptr, uint32_t t3_ptr) {
  if (V > MAX_V || J > 256 || (J & 3) != 0) return -1;
  g_head_mode = 1;
  g_D = D; g_J = J; g_V = V; g_K = 4;
  g_penalty = penalty;
  g_we_T = (float *)(uintptr_t)we_T_ptr;
  g_be   = (float *)(uintptr_t)be_ptr;
  g_wo   = (float *)(uintptr_t)wo_ptr;
  g_bo   = (float *)(uintptr_t)bo_ptr;
  g_fl   = (float *)(uintptr_t)fl_ptr;
  g_k4_dec_bias = (float *)(uintptr_t)dec_bias_ptr;
  g_k4_tables[0] = (float *)(uintptr_t)t0_ptr;
  g_k4_tables[1] = (float *)(uintptr_t)t1_ptr;
  g_k4_tables[2] = (float *)(uintptr_t)t2_ptr;
  g_k4_tables[3] = (float *)(uintptr_t)t3_ptr;
  return 0;
}

void set_penalty(float penalty) { g_penalty = penalty; }

int32_t init_pieces(uint32_t starts_ptr, uint32_t len_ptr, uint32_t off_ptr, uint32_t codes_ptr) {
  g_piece_starts = (uint8_t *)(uintptr_t)starts_ptr;
  g_piece_len = (uint8_t *)(uintptr_t)len_ptr;
  g_piece_code_off = (uint16_t *)(uintptr_t)off_ptr;
  g_piece_codes = (uint16_t *)(uintptr_t)codes_ptr;
  return 0;
}

int32_t init_wordlist(int32_t size, uint32_t code_ptr, uint32_t first_ptr, uint32_t next_ptr,
                      uint32_t listed_ptr, uint32_t ctx_id_ptr) {
  g_wl_size = size;
  g_wl_code = (uint16_t *)(uintptr_t)code_ptr;
  g_wl_first = (int32_t *)(uintptr_t)first_ptr;
  g_wl_next = (int32_t *)(uintptr_t)next_ptr;
  g_wl_listed = (uint8_t *)(uintptr_t)listed_ptr;
  g_wl_ctx_id = (uint16_t *)(uintptr_t)ctx_id_ptr;
  return 0;
}

static inline uint32_t rd_u32(const uint8_t *p, uint32_t off) {
  return (uint32_t)p[off] | ((uint32_t)p[off + 1] << 8) | ((uint32_t)p[off + 2] << 16) | ((uint32_t)p[off + 3] << 24);
}

int32_t init_context(uint32_t raw_ptr, uint32_t byte_len, double weight, double word_cost, double unlisted, double partial) {
  const uint8_t *buf = (const uint8_t *)(uintptr_t)raw_ptr;
  if (byte_len < 100) return -1;
  static const char magic[8] = "ECOCTX01";
  for (int i = 0; i < 8; ++i) if (buf[i] != (uint8_t)magic[i]) return -2;
  if (rd_u32(buf, 8) != 1u || rd_u32(buf, 96) != byte_len) return -3;
  g_wc_words = rd_u32(buf, 12);
  g_wc_pairs = rd_u32(buf, 16);
  g_wc_leaves = rd_u32(buf, 20);
  g_wc_triples = rd_u32(buf, 24);
  g_wc_bos = (int32_t)rd_u32(buf, 28);
  g_wc_scale = rd_u32(buf, 32);
  g_wc_bias = (int32_t)rd_u32(buf, 36);
  g_wc_pair_first   = (const uint32_t *)(buf + rd_u32(buf, 40 + 4 * 2));
  g_wc_leaf_first   = (const uint32_t *)(buf + rd_u32(buf, 40 + 4 * 3));
  g_wc_word_back    = (const uint8_t  *)(buf + rd_u32(buf, 40 + 4 * 4));
  g_wc_pair_word    = (const uint16_t *)(buf + rd_u32(buf, 40 + 4 * 5));
  g_wc_pair_score   = (const uint8_t  *)(buf + rd_u32(buf, 40 + 4 * 6));
  g_wc_pair_back    = (const uint8_t  *)(buf + rd_u32(buf, 40 + 4 * 7));
  g_wc_triple_first = (const uint32_t *)(buf + rd_u32(buf, 40 + 4 * 8));
  g_wc_leaf_word    = (const uint16_t *)(buf + rd_u32(buf, 40 + 4 * 9));
  g_wc_leaf_score   = (const uint8_t  *)(buf + rd_u32(buf, 40 + 4 * 10));
  g_wc_triple_word  = (const uint16_t *)(buf + rd_u32(buf, 40 + 4 * 11));
  g_wc_triple_score = (const uint8_t  *)(buf + rd_u32(buf, 40 + 4 * 12));
  const double LN10 = 2.30258509299404568402;
  g_ctx_unit = weight * LN10 / (double)g_wc_scale;
  g_ctx_word_cost = word_cost;
  g_ctx_unlisted = weight * LN10 * unlisted;
  g_ctx_partial = partial;
  g_wc_loaded = 1;
  g_scratch_base = g_heap_top;
  return 0;
}

static int32_t ensure_scratch(int32_t need_steps, int32_t need_prefixes, int32_t need_traces) {
  if (need_steps <= g_max_steps && need_prefixes <= g_prefix_cap && need_traces <= g_trace_cap) return 0;
  int32_t sc = g_max_steps > 0 ? g_max_steps : 512;
  while (sc < need_steps) sc *= 2;
  int32_t pc = g_prefix_cap > 0 ? g_prefix_cap : 65536;
  while (pc < need_prefixes) pc *= 2;
  int32_t tc = g_trace_cap > 0 ? g_trace_cap : 32768;
  while (tc < need_traces) tc *= 2;
  // Rewind scratch arena cleanly so growing never leaks prior buffers
  if (g_scratch_base > 0) g_heap_top = g_scratch_base;
  g_logits_buf = (float *)(uintptr_t)wasm_alloc((uint32_t)sc * (uint32_t)g_V * sizeof(float));
  g_rows_buf   = (float *)(uintptr_t)wasm_alloc((uint32_t)sc * (uint32_t)g_D * sizeof(float));
  g_e_buf      = (float *)(uintptr_t)wasm_alloc((uint32_t)sc * (uint32_t)g_J * sizeof(float));
  g_picks_out  = (int32_t *)(uintptr_t)wasm_alloc((uint32_t)sc * sizeof(int32_t));
  g_prefixes   = (PrefixNode *)(uintptr_t)wasm_alloc((uint32_t)pc * sizeof(PrefixNode));
  g_traces     = (TraceNode *)(uintptr_t)wasm_alloc((uint32_t)tc * sizeof(TraceNode));
  if (!g_logits_buf || !g_rows_buf || !g_e_buf || !g_picks_out || !g_prefixes || !g_traces) return -1;
  g_max_steps = sc;
  g_prefix_cap = pc;
  g_trace_cap = tc;
  return 0;
}

int32_t ensure_io_capacity(int32_t steps, int32_t width, int32_t shortlist_limit) {
  int32_t est_p = steps * (width * (shortlist_limit + 4)) + 1024;
  int32_t max_p = (width > 32) ? 1200000 : 262144;
  if (est_p > max_p) est_p = max_p;
  int32_t est_t = steps * width * 2 + 128;
  return ensure_scratch(steps, est_p, est_t);
}

uint32_t logits_ptr(void) { return (uint32_t)(uintptr_t)g_logits_buf; }
uint32_t rows_ptr(void)   { return (uint32_t)(uintptr_t)g_rows_buf; }
uint32_t e_ptr(void)      { return (uint32_t)(uintptr_t)g_e_buf; }
uint32_t picks_ptr(void)  { return (uint32_t)(uintptr_t)g_picks_out; }
uint32_t d_in_ptr(void)   { return (uint32_t)(uintptr_t)g_d_in; }
uint32_t all_z_ptr(void)  { return (uint32_t)(uintptr_t)g_all_z; }

// Fast SIMD f32x4 full-vocab scoring for DictationHead / applyWordList rechecks using already-loaded frame t.
void score_all_vocab(int32_t t, int32_t flag) {
  const int32_t J = g_J, V = g_V;
  const float *e = g_e_buf + t * J;
  const float *fl = g_fl + flag * J;
  for (int32_t j = 0; j < J; j += 4) {
    v128_t x = wasm_f32x4_add(wasm_f32x4_add(wasm_v128_load(e + j), wasm_v128_load(g_d_in + j)), wasm_v128_load(fl + j));
    wasm_v128_store(g_hidden + j, tanh_f32x4(x));
  }
  const float *lg = g_logits_buf + t * V;
  for (int32_t v = 0; v < V; ++v) {
    const float *w = g_wo + v * J;
    v128_t acc0 = wasm_f32x4_splat(0.0f);
    v128_t acc1 = wasm_f32x4_splat(0.0f);
    for (int32_t j = 0; j < J; j += 8) {
      acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(wasm_v128_load(w + j), wasm_v128_load(g_hidden + j)));
      acc1 = wasm_f32x4_add(acc1, wasm_f32x4_mul(wasm_v128_load(w + j + 4), wasm_v128_load(g_hidden + j + 4)));
    }
    v128_t acc = wasm_f32x4_add(acc0, acc1);
    float dot = wasm_f32x4_extract_lane(acc, 0) + wasm_f32x4_extract_lane(acc, 1)
              + wasm_f32x4_extract_lane(acc, 2) + wasm_f32x4_extract_lane(acc, 3);
    g_all_z[v] = (double)lg[v] + (double)g_bo[v] + (double)dot;
  }
  g_all_z[0] -= (double)g_penalty;
}
uint32_t out_toks_ptr(void) { return (uint32_t)(uintptr_t)g_out_toks; }
int32_t  out_toks_len(void) { return g_out_len; }
int32_t  nbest_count(void)  { return g_nbest_count; }
uint32_t nbest_tok_off_ptr(void)  { return (uint32_t)(uintptr_t)g_nbest_tok_off; }
uint32_t nbest_tok_len_ptr(void)  { return (uint32_t)(uintptr_t)g_nbest_tok_len; }
uint32_t nbest_score_ptr(void)    { return (uint32_t)(uintptr_t)g_nbest_score; }
uint32_t nbest_log_ac_ptr(void)   { return (uint32_t)(uintptr_t)g_nbest_log_ac; }
uint32_t nbest_ctx_rank_ptr(void) { return (uint32_t)(uintptr_t)g_nbest_ctx_rank; }
uint32_t nbest_units_ptr(void)    { return (uint32_t)(uintptr_t)g_nbest_units; }
uint32_t nbest_words_ptr(void)    { return (uint32_t)(uintptr_t)g_nbest_words; }
uint32_t nbest_off_ptr(void)      { return (uint32_t)(uintptr_t)g_nbest_off; }
uint32_t ctx_cache_hits(void)     { return g_ctx_cache_hits; }
uint32_t ctx_cache_misses(void)   { return g_ctx_cache_misses; }

// ---- Core hot-loop helpers ----

static inline int32_t wl_step(int32_t node, uint16_t c) {
  for (int32_t kid = g_wl_first[node]; kid != -1; kid = g_wl_next[kid]) {
    if (g_wl_code[kid] == c) return kid;
  }
  return -1;
}

static inline int32_t wl_walk_piece(int32_t node, uint16_t piece_id) {
  if (node < 0) return -1;
  uint32_t off = g_piece_code_off[piece_id];
  uint32_t len = g_piece_len[piece_id];
  for (uint32_t i = 0; i < len && node >= 0; ++i) {
    node = wl_step(node, g_piece_codes[off + i]);
  }
  return node;
}

static inline int32_t bsearch_u16(const uint16_t *arr, uint32_t low, uint32_t high, uint16_t x) {
  uint32_t end = high;
  while (low < high) {
    uint32_t mid = (low + high) >> 1;
    if (arr[mid] < x) low = mid + 1;
    else high = mid;
  }
  return (low < end && arr[low] == x) ? (int32_t)low : -1;
}

static inline int32_t wc_score(int32_t w, int32_t p, int32_t x, int32_t *out_w, int32_t *out_p) {
  int32_t bias = g_wc_bias;
  int32_t back = (p >= 0) ? ((int32_t)g_wc_pair_back[p] - bias) : 0;
  if (x < 0) {
    *out_w = -1;
    *out_p = -1;
    return back + ((w >= 0) ? ((int32_t)g_wc_word_back[w] - bias) : 0);
  }
  int32_t q = -1, lower = 0;
  if (w >= 0) {
    q = bsearch_u16(g_wc_pair_word, g_wc_pair_first[w], g_wc_pair_first[w + 1], (uint16_t)x);
    if (q >= 0) {
      lower = (int32_t)g_wc_pair_score[q] - bias;
    } else {
      int32_t leaf = bsearch_u16(g_wc_leaf_word, g_wc_leaf_first[w], g_wc_leaf_first[w + 1], (uint16_t)x);
      lower = ((leaf >= 0) ? (int32_t)g_wc_leaf_score[leaf] : (int32_t)g_wc_word_back[w]) - bias;
    }
  }
  *out_w = x;
  *out_p = q;
  if (p >= 0) {
    int32_t t = bsearch_u16(g_wc_triple_word, g_wc_triple_first[p], g_wc_triple_first[p + 1], (uint16_t)x);
    if (t >= 0) return (int32_t)g_wc_triple_score[t] - bias;
  }
  return back + lower;
}

static inline void finish_word(int32_t idx) {
  PrefixNode *pr = &g_prefixes[idx];
  if (pr->has_done) return;
  pr->has_done = 1;
  if (pr->open_len == 0) {
    pr->done_units = pr->units;
    pr->done_count = pr->count;
    pr->done_off = pr->off;
    pr->done_tw = pr->tw;
    pr->done_tp = pr->tp;
    return;
  }
  int32_t listed = (pr->trie_node >= 0 && g_wl_listed[pr->trie_node] != 0) ? 1 : 0;
  int32_t cid = -1;
  if (listed) {
    uint16_t raw_id = g_wl_ctx_id[pr->trie_node];
    if (raw_id != CONTEXT_ID_ABSENT) cid = (int32_t)raw_id;
  }
  int32_t nw, np;
  int32_t sc = wc_score(pr->tw, pr->tp, cid, &nw, &np);
  pr->done_units = pr->units + sc;
  pr->done_count = pr->count + 1;
  pr->done_off = pr->off + (listed ? 0 : 1);
  pr->done_tw = nw;
  pr->done_tp = np;
}

static inline double context_rank(int32_t idx) {
  PrefixNode *pr = &g_prefixes[idx];
  if (pr->has_rank) return pr->rank;
  pr->has_rank = 1;
  int32_t pidx = pr->parent;
  uint16_t id = pr->id;
  int32_t begins = (id > 1 && g_piece_starts[id]) ? 1 : 0;
  if (begins) {
    finish_word(pidx);
    PrefixNode *par = &g_prefixes[pidx];
    pr->units = par->done_units;
    pr->count = par->done_count;
    pr->off = par->done_off;
    pr->tw = par->done_tw;
    pr->tp = par->done_tp;
    pr->open_len = (id > 1) ? g_piece_len[id] : 0;
    pr->trie_node = (id > 1) ? wl_walk_piece(0, id) : 0;
  } else {
    PrefixNode *par = &g_prefixes[pidx];
    pr->units = par->units;
    pr->count = par->count;
    pr->off = par->off;
    pr->tw = par->tw;
    pr->tp = par->tp;
    pr->open_len = par->open_len + ((id > 1) ? g_piece_len[id] : 0);
    pr->trie_node = (id > 1) ? wl_walk_piece(par->trie_node, id) : par->trie_node;
  }
  double rank = g_ctx_unit * (double)pr->units + g_ctx_word_cost * (double)pr->count + g_ctx_unlisted * (double)pr->off;
  if (pr->open_len > 0 && pr->trie_node < 0) {
    double mult = ((double)pr->open_len > LONG_WORD_LEN) ? ((double)pr->open_len / LONG_WORD_LEN) : 1.0;
    rank += g_ctx_partial * mult;
  }
  pr->rank = rank;
  return rank;
}

static inline int32_t extend_prefix(int32_t pidx, uint16_t id) {
  PrefixNode *par = &g_prefixes[pidx];
  for (int32_t c = par->child_head; c != -1; c = g_prefixes[c].next_sibling) {
    if (g_prefixes[c].id == id) return c;
  }
  if (g_prefix_len >= g_prefix_cap) return -1;
  int32_t nidx = g_prefix_len++;
  PrefixNode *n = &g_prefixes[nidx];
  n->parent = pidx;
  n->child_head = -1;
  n->next_sibling = par->child_head;
  par->child_head = nidx;
  n->id = id;
  n->last0 = par->id;
  n->has_done = 0;
  n->has_rank = 0;
  return nidx;
}

// Cache-free FactorizedHead(k=4): d = dec_bias + T0[l0] + T1[l1] + T2[l2] + T3[l3] via f32x4 SIMD.
static inline const float *head_context_k4(int32_t pidx) {
  const PrefixNode *p3 = &g_prefixes[pidx];
  uint16_t l3 = p3->id;
  uint16_t l2 = p3->last0;
  uint16_t l1 = 0, l0 = 0;
  int32_t par = p3->parent;
  if (par >= 0) {
    l1 = g_prefixes[par].last0;
    int32_t gpar = g_prefixes[par].parent;
    if (gpar >= 0) l0 = g_prefixes[gpar].last0;
  }
  const int32_t J = g_J;
  const float *r0 = g_k4_tables[0] + (uint32_t)l0 * (uint32_t)J;
  const float *r1 = g_k4_tables[1] + (uint32_t)l1 * (uint32_t)J;
  const float *r2 = g_k4_tables[2] + (uint32_t)l2 * (uint32_t)J;
  const float *r3 = g_k4_tables[3] + (uint32_t)l3 * (uint32_t)J;
  for (int32_t j = 0; j < J; j += 4) {
    v128_t acc = wasm_v128_load(g_k4_dec_bias + j);
    acc = wasm_f32x4_add(acc, wasm_v128_load(r0 + j));
    acc = wasm_f32x4_add(acc, wasm_v128_load(r1 + j));
    acc = wasm_f32x4_add(acc, wasm_v128_load(r2 + j));
    acc = wasm_f32x4_add(acc, wasm_v128_load(r3 + j));
    wasm_v128_store(g_d_k4 + j, acc);
  }
  return g_d_k4;
}

// Compute or fetch Head context vector d[0..J-1] for (last0, last1) using bounded 8192-slot direct cache.
static inline const float *head_context(uint16_t last0, uint16_t last1) {
  uint32_t key = ((uint32_t)last0 << 16) | (uint32_t)last1;
  uint32_t slot = (((uint32_t)last0 * 2654435761u) ^ ((uint32_t)last1 * 2246822519u)) & (CTX_CACHE_SIZE - 1u);
  float *dst = g_ctx_vecs + slot * (uint32_t)g_J;
  if (g_ctx_keys[slot] == key) {
    g_ctx_cache_hits += 1;
    return dst;
  }
  g_ctx_cache_misses += 1;
  float mixed[256];
  const int32_t P = g_P, per = g_per, out_per = P / g_groups, J = g_J;
  const float *e0 = g_emb + (uint32_t)last0 * (uint32_t)P;
  const float *e1 = g_emb + (uint32_t)last1 * (uint32_t)P;
  for (int32_t oc = 0; oc < P; ++oc) {
    int32_t g = oc / out_per;
    int32_t base_e = g * per;
    const float *wc = g_wc + (oc * per) * 2;
    float s = g_bc[oc];
    for (int32_t c = 0; c < per; ++c) {
      s += wc[c * 2] * e0[base_e + c] + wc[c * 2 + 1] * e1[base_e + c];
    }
    mixed[oc] = s > 0.0f ? s : 0.0f;
  }
  for (int32_t i = 0; i < J; ++i) {
    const float *wd = g_wd + i * P;
    v128_t acc = wasm_f32x4_splat(0.0f);
    for (int32_t c = 0; c < P; c += 4) {
      acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_v128_load(wd + c), wasm_v128_load(mixed + c)));
    }
    float sum = wasm_f32x4_extract_lane(acc, 0) + wasm_f32x4_extract_lane(acc, 1)
              + wasm_f32x4_extract_lane(acc, 2) + wasm_f32x4_extract_lane(acc, 3);
    dst[i] = g_bd[i] + sum;
  }
  g_ctx_keys[slot] = key;
  return dst;
}

// SIMD f32x4 acoustic projection for frame t: e[t] = rows[t] @ we_T + be
static inline void project_frame(int32_t t) {
  const int32_t D = g_D, J = g_J;
  const float *row = g_rows_buf + t * D;
  float *out = g_e_buf + t * J;
  for (int32_t j = 0; j < J; j += 8) {
    v128_t s0 = wasm_v128_load(g_be + j);
    v128_t s1 = wasm_v128_load(g_be + j + 4);
    for (int32_t c = 0; c < D; ++c) {
      v128_t v = wasm_f32x4_splat(row[c]);
      const float *w = g_we_T + c * J + j;
      s0 = wasm_f32x4_add(s0, wasm_f32x4_mul(wasm_v128_load(w), v));
      s1 = wasm_f32x4_add(s1, wasm_f32x4_mul(wasm_v128_load(w + 4), v));
    }
    wasm_v128_store(out + j, s0);
    wasm_v128_store(out + j + 4, s1);
  }
}

// Exact shortlist matching LivePrefixReader.shortlist (blank 0 + top `limit` + beam prefix IDs)
static int32_t build_shortlist(int32_t t, int32_t limit, int32_t beam_len, int32_t use_head) {
  const float *lg = g_logits_buf + t * g_V;
  int32_t top_id[MAX_SHORTLIST];
  float top_sc[MAX_SHORTLIST];
  int32_t cnt = 0;
  for (int32_t id = 1; id < g_V; ++id) {
    float sc = lg[id] + (use_head ? g_bo[id] : 0.0f);
    if (cnt == limit && sc <= top_sc[cnt - 1]) continue;
    int32_t i = cnt < limit ? cnt++ : limit - 1;
    while (i > 0 && top_sc[i - 1] < sc) {
      top_sc[i] = top_sc[i - 1];
      top_id[i] = top_id[i - 1];
      --i;
    }
    top_sc[i] = sc;
    top_id[i] = id;
  }
  uint32_t st = ++g_short_stamp;
  if (st == 0) {
    for (int32_t v = 0; v < g_V; ++v) g_short_seen[v] = 0;
    st = g_short_stamp = 1;
  }
  int32_t n = 0;
  g_short_ids[n++] = 0;
  g_short_seen[0] = st;
  for (int32_t i = 0; i < cnt; ++i) {
    int32_t id = top_id[i];
    if (g_short_seen[id] != st) {
      g_short_seen[id] = st;
      g_short_ids[n++] = id;
    }
  }
  for (int32_t b = 0; b < beam_len; ++b) {
    int32_t id = (int32_t)g_prefixes[g_beam[b].prefix].id;
    if (id < g_V && g_short_seen[id] != st && n < MAX_SHORTLIST) {
      g_short_seen[id] = st;
      g_short_ids[n++] = id;
    }
  }
  // Pre-gather shortlisted wo rows contiguously for cache-hot f32x4 dot products
  if (use_head) {
    const int32_t J = g_J;
    for (int32_t i = 0; i < n; ++i) {
      const float *src = g_wo + g_short_ids[i] * J;
      float *dst = g_short_wo + i * J;
      for (int32_t j = 0; j < J; j += 4) wasm_v128_store(dst + j, wasm_v128_load(src + j));
    }
  }
  return n;
}

// SIMD f32x4 probabilities for frame t, shortlisted IDs [0..n-1], context vector d, flag in {0, 1}
static void compute_probs(int32_t t, int32_t n, const float *d, int32_t flag, int32_t use_head) {
  const float *lg = g_logits_buf + t * g_V;
  double peak = -1e300;
  if (!use_head) {
    for (int32_t i = 0; i < n; ++i) {
      int32_t id = g_short_ids[i];
      double sc = (double)lg[id] - (id == 0 ? (double)g_penalty : 0.0);
      g_scores[i] = sc;
      if (sc > peak) peak = sc;
    }
  } else {
    const int32_t J = g_J;
    const float *e = g_e_buf + t * J;
    const float *fl = g_fl + flag * J;
    for (int32_t j = 0; j < J; j += 4) {
      v128_t x = wasm_f32x4_add(wasm_f32x4_add(wasm_v128_load(e + j), wasm_v128_load(d + j)), wasm_v128_load(fl + j));
      wasm_v128_store(g_hidden + j, tanh_f32x4(x));
    }
    for (int32_t i = 0; i < n; ++i) {
      int32_t id = g_short_ids[i];
      const float *w = g_short_wo + i * J;
      v128_t acc0 = wasm_f32x4_splat(0.0f);
      v128_t acc1 = wasm_f32x4_splat(0.0f);
      for (int32_t j = 0; j < J; j += 8) {
        acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(wasm_v128_load(w + j), wasm_v128_load(g_hidden + j)));
        acc1 = wasm_f32x4_add(acc1, wasm_f32x4_mul(wasm_v128_load(w + j + 4), wasm_v128_load(g_hidden + j + 4)));
      }
      v128_t acc = wasm_f32x4_add(acc0, acc1);
      float dot = wasm_f32x4_extract_lane(acc, 0) + wasm_f32x4_extract_lane(acc, 1)
                + wasm_f32x4_extract_lane(acc, 2) + wasm_f32x4_extract_lane(acc, 3);
      double sc = (double)lg[id] + (double)g_bo[id] + (double)dot;
      if (id == 0) sc -= (double)g_penalty;
      g_scores[i] = sc;
      if (sc > peak) peak = sc;
    }
  }
  double sum = 0.0;
  for (int32_t i = 0; i < n; ++i) {
    double ex = exp_d(g_scores[i] - peak);
    g_probs[i] = ex;
    sum += ex;
  }
  double inv_sum = 1.0 / sum;
  for (int32_t i = 0; i < n; ++i) g_probs[i] *= inv_sum;
}

static inline void propagate_next(
    int32_t *cand_count, int32_t prefix, int32_t flag, double prob,
    const BeamState *src, int32_t prev_flag) {
  uint32_t slot = ((uint32_t)prefix * 2654435761u) & (NEXT_HT_SIZE - 1u);
  int32_t idx = -1;
  while (g_ht_gen[slot] == g_cur_gen) {
    if (g_ht_key[slot] == prefix) {
      idx = g_ht_val[slot];
      break;
    }
    slot = (slot + 1u) & (NEXT_HT_SIZE - 1u);
  }
  if (idx < 0) {
    idx = (*cand_count)++;
    g_ht_gen[slot] = g_cur_gen;
    g_ht_key[slot] = prefix;
    g_ht_val[slot] = idx;
    BeamState *st = &g_cands[idx];
    st->prefix = prefix;
    st->mass0 = 0.0; st->mass1 = 0.0;
    st->best0 = 0.0; st->best1 = 0.0;
    st->trace0 = -1; st->trace1 = -1;
    st->total = 0.0; st->key = -1e300;
  }
  BeamState *dst = &g_cands[idx];
  double sm = prev_flag ? src->mass1 : src->mass0;
  double sb = prev_flag ? src->best1 : src->best0;
  int32_t st_tr = prev_flag ? src->trace1 : src->trace0;
  double bval = sb * prob;
  if (flag == 0) {
    dst->mass0 += sm * prob;
    if (bval > dst->best0) { dst->best0 = bval; dst->trace0 = st_tr; }
  } else {
    dst->mass1 += sm * prob;
    if (bval > dst->best1) { dst->best1 = bval; dst->trace1 = st_tr; }
  }
}

// Stable descending merge sort on candidate indices by g_cands[i].key
static void sort_cands_desc(int32_t n) {
  for (int32_t i = 0; i < n; ++i) g_cand_idx[i] = i;
  for (int32_t width = 1; width < n; width <<= 1) {
    for (int32_t left = 0; left < n; left += 2 * width) {
      int32_t mid = left + width;
      int32_t right = left + 2 * width;
      if (mid > n) mid = n;
      if (right > n) right = n;
      int32_t i = left, j = mid, k = left;
      while (i < mid && j < right) {
        double ka = g_cands[g_cand_idx[i]].key;
        double kb = g_cands[g_cand_idx[j]].key;
        if (ka >= kb) g_cand_idx_tmp[k++] = g_cand_idx[i++];
        else g_cand_idx_tmp[k++] = g_cand_idx[j++];
      }
      while (i < mid) g_cand_idx_tmp[k++] = g_cand_idx[i++];
      while (j < right) g_cand_idx_tmp[k++] = g_cand_idx[j++];
    }
    for (int32_t i = 0; i < n; ++i) g_cand_idx[i] = g_cand_idx_tmp[i];
  }
}

// Full context-table prefix beam decode matching LivePrefixReader.readContext.
// Returns 0 on success, <0 on error.
int32_t decode_context(
    int32_t steps, int32_t width, double prune, int32_t shortlist_limit,
    int32_t want_picks, int32_t closed, int32_t want_nbest, int32_t use_head,
    int32_t init_last0, int32_t init_last1, int32_t init_prev_flag,
    int32_t init_tw, int32_t init_tp, int32_t init_open_len, int32_t init_trie_node) {
  if (!g_wc_loaded || steps < 0 || width < 1 || width > MAX_BEAM) return -1;
  if (steps == 0) {
    g_out_len = 0;
    g_nbest_count = 0;
    return 0;
  }
  if (steps > g_max_steps || g_prefix_cap == 0 || (want_picks && g_trace_cap == 0)) return -2;

  g_prefix_len = 1;
  g_trace_len = 0;
  PrefixNode *root = &g_prefixes[0];
  root->parent = -1;
  root->child_head = -1;
  root->next_sibling = -1;
  root->id = (uint16_t)init_last1;
  root->last0 = (uint16_t)init_last0;
  root->units = 0;
  root->count = 0;
  root->off = 0;
  root->tw = init_tw;
  root->tp = init_tp;
  root->open_len = (uint16_t)init_open_len;
  root->trie_node = init_trie_node;
  root->rank = 0.0;
  root->has_done = 0;
  root->has_rank = 1;

  int32_t beam_len = 1;
  g_beam[0].prefix = 0;
  g_beam[0].mass0 = init_prev_flag ? 0.0 : 1.0;
  g_beam[0].mass1 = init_prev_flag ? 1.0 : 0.0;
  g_beam[0].best0 = g_beam[0].mass0;
  g_beam[0].best1 = g_beam[0].mass1;
  g_beam[0].trace0 = -1;
  g_beam[0].trace1 = -1;
  g_beam[0].total = 1.0;
  g_beam[0].key = 0.0;

  for (int32_t t = 0; t < steps; ++t) {
    if (use_head) project_frame(t);
    int32_t n_short = build_shortlist(t, shortlist_limit, beam_len, use_head);
    g_cur_gen += 1;
    if (g_cur_gen == 0) {
      for (uint32_t i = 0; i < NEXT_HT_SIZE; ++i) g_ht_gen[i] = 0;
      g_cur_gen = 1;
    }
    int32_t cand_count = 0;

    for (int32_t b = 0; b < beam_len; ++b) {
      const BeamState *s = &g_beam[b];
      int32_t pidx = s->prefix;
      const PrefixNode *pr = &g_prefixes[pidx];
      const float *ctx_vec = NULL;
      if (use_head) {
        ctx_vec = (g_head_mode == 1) ? head_context_k4(pidx) : head_context(pr->last0, pr->id);
      }
      for (int32_t flag = 0; flag < 2; ++flag) {
        double sm = flag ? s->mass1 : s->mass0;
        if (sm == 0.0) continue;
        compute_probs(t, n_short, ctx_vec, flag, use_head);
        propagate_next(&cand_count, pidx, 0, g_probs[0], s, flag);
        for (int32_t i = 1; i < n_short; ++i) {
          uint16_t id = (uint16_t)g_short_ids[i];
          int32_t target = (flag && g_prefixes[pidx].id == id) ? pidx : extend_prefix(pidx, id);
          if (target < 0) return -4;
          propagate_next(&cand_count, target, 1, g_probs[i], s, flag);
        }
      }
    }

    for (int32_t i = 0; i < cand_count; ++i) {
      BeamState *st = &g_cands[i];
      st->total = st->mass0 + st->mass1;
      double rk = context_rank(st->prefix);
      st->key = st->total > 0.0 ? (log_d(st->total) + rk) : (-1.0 / 0.0);
    }

    sort_cands_desc(cand_count);
    int32_t keep = cand_count < width ? cand_count : width;
    if (prune > 0.0 && keep > 1) {
      double floor_key = g_cands[g_cand_idx[0]].key - prune;
      while (keep > 1 && g_cands[g_cand_idx[keep - 1]].key < floor_key) --keep;
    }

    beam_len = keep;
    for (int32_t i = 0; i < keep; ++i) g_beam[i] = g_cands[g_cand_idx[i]];
    double scale = g_beam[0].mass0 + g_beam[0].mass1;
    double inv_scale = 1.0 / scale;
    for (int32_t i = 0; i < keep; ++i) {
      BeamState *s = &g_beam[i];
      if (want_picks) {
        if (s->best0 > 0.0) {
          int32_t tid = g_trace_len++;
          g_traces[tid].prev = s->trace0;
          g_traces[tid].id = 0;
          s->trace0 = tid;
        }
        if (s->best1 > 0.0) {
          int32_t tid = g_trace_len++;
          g_traces[tid].prev = s->trace1;
          g_traces[tid].id = g_prefixes[s->prefix].id;
          s->trace1 = tid;
        }
      }
      s->mass0 *= inv_scale;
      s->mass1 *= inv_scale;
      s->best0 *= inv_scale;
      s->best1 *= inv_scale;
    }
  }

  // Final scoring & ranking
  int32_t win_idx = 0;
  double top_key = -1.0 / 0.0;
  for (int32_t i = 0; i < beam_len; ++i) {
    BeamState *s = &g_beam[i];
    double tot = s->mass0 + s->mass1;
    double log_ac = tot > 0.0 ? log_d(tot) : (-1.0 / 0.0);
    double ctx_sc;
    int32_t u_val, w_val, o_val;
    if (closed) {
      finish_word(s->prefix);
      const PrefixNode *pr = &g_prefixes[s->prefix];
      u_val = pr->done_units;
      w_val = pr->done_count;
      o_val = pr->done_off;
      ctx_sc = g_ctx_unit * (double)u_val + g_ctx_word_cost * (double)w_val + g_ctx_unlisted * (double)o_val;
    } else {
      const PrefixNode *pr = &g_prefixes[s->prefix];
      u_val = pr->units;
      w_val = pr->count;
      o_val = pr->off;
      ctx_sc = pr->rank;
    }
    double key = tot > 0.0 ? (log_ac + ctx_sc) : (-1.0 / 0.0);
    g_cands[i] = *s;
    g_cands[i].key = key;
    g_nbest_score[i] = key;
    g_nbest_log_ac[i] = log_ac;
    g_nbest_ctx_rank[i] = ctx_sc;
    g_nbest_units[i] = u_val;
    g_nbest_words[i] = w_val;
    g_nbest_off[i] = o_val;
    if (closed) {
      if (tot > 0.0 && key > top_key) {
        top_key = key;
        win_idx = i;
      }
    }
  }

  // Extract winning picks
  const BeamState *winner = &g_beam[win_idx];
  if (want_picks) {
    int32_t tr = (winner->best1 > winner->best0) ? winner->trace1 : winner->trace0;
    for (int32_t t = steps - 1; t >= 0; --t) {
      g_picks_out[t] = (tr >= 0) ? (int32_t)g_traces[tr].id : 0;
      if (tr >= 0) tr = g_traces[tr].prev;
    }
  }

  // Extract winning piece sequence (reversed from root)
  int32_t len = 0;
  for (int32_t node = winner->prefix; node > 0; node = g_prefixes[node].parent) {
    if (len < MAX_OUT_TOKS) g_out_toks[len++] = (int32_t)g_prefixes[node].id;
  }
  for (int32_t a = 0, b = len - 1; a < b; ++a, --b) {
    int32_t tmp = g_out_toks[a];
    g_out_toks[a] = g_out_toks[b];
    g_out_toks[b] = tmp;
  }
  g_out_len = len;

  // Optionally populate sorted N-best entries in g_out_toks[len..]
  if (want_nbest > 0) {
    sort_cands_desc(beam_len);
    int32_t pos = len;
    int32_t out_n = 0;
    // Save sorted metrics into temp arrays before overwriting g_nbest_*
    double s_sc[MAX_BEAM], s_ac[MAX_BEAM], s_rk[MAX_BEAM];
    int32_t s_u[MAX_BEAM], s_w[MAX_BEAM], s_o[MAX_BEAM];
    for (int32_t k = 0; k < beam_len; ++k) {
      int32_t bi = g_cand_idx[k];
      int32_t start = pos;
      for (int32_t node = g_beam[bi].prefix; node > 0; node = g_prefixes[node].parent) {
        if (pos < MAX_OUT_TOKS) g_out_toks[pos++] = (int32_t)g_prefixes[node].id;
      }
      for (int32_t a = start, b = pos - 1; a < b; ++a, --b) {
        int32_t tmp = g_out_toks[a];
        g_out_toks[a] = g_out_toks[b];
        g_out_toks[b] = tmp;
      }
      g_nbest_tok_off[out_n] = start;
      g_nbest_tok_len[out_n] = pos - start;
      s_sc[out_n] = g_nbest_score[bi];
      s_ac[out_n] = g_nbest_log_ac[bi];
      s_rk[out_n] = g_nbest_ctx_rank[bi];
      s_u[out_n]  = g_nbest_units[bi];
      s_w[out_n]  = g_nbest_words[bi];
      s_o[out_n]  = g_nbest_off[bi];
      out_n++;
    }
    for (int32_t k = 0; k < out_n; ++k) {
      g_nbest_score[k] = s_sc[k];
      g_nbest_log_ac[k] = s_ac[k];
      g_nbest_ctx_rank[k] = s_rk[k];
      g_nbest_units[k] = s_u[k];
      g_nbest_words[k] = s_w[k];
      g_nbest_off[k] = s_o[k];
    }
    g_nbest_count = out_n;
  } else {
    g_nbest_count = 0;
  }

  return 0;
}
