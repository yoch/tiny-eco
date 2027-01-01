// Zero-dependency WASM SIMD128 kernel for tiny-eco-fr Cloze Homophone Bi-GRU.
// Accelerates:
//   - 2-layer causal Forward / Backward GRU trie steps with in-WASM hidden state pools
//   - Contextual Cloze MLP projection (ctx_fc1 + tanh + ctx_fc2)
//   - Contiguous 128-anchor matrix-vector scoring + exact double-precision logsumexp
// Supports arbitrary (D, H, M, P, nAnc) divisible by 4 via aligned dynamic bump allocation.

#include <stdint.h>
#include <wasm_simd128.h>

#define BIGRU_ABI_VERSION 1

extern unsigned char __heap_base;
static uint32_t heap_top = 0;

static inline uint32_t align16(uint32_t x) { return (x + 15u) & ~15u; }

static void ensure_memory(uint32_t end_bytes) {
  uint32_t cur_bytes = (uint32_t)__builtin_wasm_memory_size(0) << 16;
  if (end_bytes <= cur_bytes) return;
  uint32_t need_pages = ((end_bytes - cur_bytes) + 65535u) >> 16;
  __builtin_wasm_memory_grow(0, need_pages);
}

uint32_t abi_version(void) { return BIGRU_ABI_VERSION; }

uint32_t wasm_alloc(uint32_t bytes) {
  if (heap_top == 0) heap_top = align16((uint32_t)(uintptr_t)&__heap_base);
  uint32_t ptr = align16(heap_top);
  uint32_t end = align16(ptr + bytes);
  ensure_memory(end);
  heap_top = end;
  return ptr;
}

uint32_t wasm_heap_bytes(void) { return heap_top; }

// ---- High-precision freestanding IEEE-754 exp / tanh / log (no libm, <1e-12 rel err) ----
static inline double exp_d(double x) {
  if (x > 700.0) x = 700.0;
  if (x < -700.0) return 0.0;
  const double INV_LN2 = 1.44269504088896340736;
  const double LN2_HI = 0.69314718036912381649;
  const double LN2_LO = 1.90821492927058770002e-10;
  double kf = x * INV_LN2 + (x >= 0.0 ? 0.5 : -0.5);
  int32_t k = (int32_t)kf;
  if (x < 0.0 && (double)k > x * INV_LN2 + 0.5) k -= 1;
  double r = (x - (double)k * LN2_HI) - (double)k * LN2_LO;
  // Degree-11 Horner polynomial for exp(r) on |r| <= 0.347
  double p = 1.0 / 39916800.0;
  p = 1.0 / 3628800.0 + r * p;
  p = 1.0 / 362880.0 + r * p;
  p = 1.0 / 40320.0 + r * p;
  p = 1.0 / 5040.0 + r * p;
  p = 1.0 / 720.0 + r * p;
  p = 1.0 / 120.0 + r * p;
  p = 1.0 / 24.0 + r * p;
  p = 1.0 / 6.0 + r * p;
  p = 0.5 + r * p;
  p = 1.0 + r * p;
  p = 1.0 + r * p;
  union { uint64_t u; double d; } scale;
  int64_t exp_bits = (int64_t)(k + 1023);
  if (exp_bits <= 0) return 0.0;
  if (exp_bits >= 2047) return 1e308;
  scale.u = (uint64_t)exp_bits << 52;
  return p * scale.d;
}

static inline double sigmoid_d(double x) {
  if (x >= 0.0) {
    double e = exp_d(-x);
    return 1.0 / (1.0 + e);
  }
  double e = exp_d(x);
  return e / (1.0 + e);
}

static inline double tanh_d(double x) {
  if (x > 20.0) return 1.0;
  if (x < -20.0) return -1.0;
  if (x > -1e-4 && x < 1e-4) {
    double x2 = x * x;
    return x * (1.0 - x2 * (1.0 / 3.0 - x2 * (2.0 / 15.0)));
  }
  double e = exp_d(2.0 * x);
  return (e - 1.0) / (e + 1.0);
}

static inline double log_d(double x) {
  if (x <= 0.0) return -1e30;
  union { double d; uint64_t u; } v;
  v.d = x;
  int32_t e = (int32_t)((v.u >> 52) & 0x7FFu) - 1023;
  v.u = (v.u & 0x000FFFFFFFFFFFFFULL) | (1023ULL << 52);
  double m = v.d;  // m in [1, 2)
  if (m > 1.4142135623730950488) {
    m *= 0.5;
    e += 1;
  }
  double u = (m - 1.0) / (m + 1.0);
  double u2 = u * u;
  double s = 1.0 / 13.0;
  s = 1.0 / 11.0 + u2 * s;
  s = 1.0 / 9.0 + u2 * s;
  s = 1.0 / 7.0 + u2 * s;
  s = 1.0 / 5.0 + u2 * s;
  s = 1.0 / 3.0 + u2 * s;
  s = 1.0 + u2 * s;
  return (double)e * 0.69314718055994530942 + 2.0 * u * s;
}

// ---- Model state & aligned buffers ----
static int32_t g_D = 0, g_H = 0, g_M = 0, g_P = 0, g_nAnc = 0;
static int32_t g_maxNodes = 0, g_maxLen = 0;

// Weights
static float *w_fwd_ih0, *w_fwd_hh0, *b_fwd_ih0, *b_fwd_hh0;
static float *w_fwd_ih1, *w_fwd_hh1, *b_fwd_ih1, *b_fwd_hh1;
static float *w_bwd_ih0, *w_bwd_hh0, *b_bwd_ih0, *b_bwd_hh0;
static float *w_bwd_ih1, *w_bwd_hh1, *b_bwd_ih1, *b_bwd_hh1;
static float *w_fc1, *b_fc1, *w_fc2, *b_fc2;
static float *w_anc, *b_anc;

// Trie pools: slot 0 = BOS/EOS state, slots 1..maxNodes-1 = trie nodes
static float *pool_fwd_h0, *pool_fwd_h1;
static float *pool_bwd_h0, *pool_bwd_h1;

// Per-call scratch & I/O buffers
static float *buf_x;          // [D]
static float *buf_zero_h;     // [H]
static float *buf_gates_i;    // [3*H]
static float *buf_gates_h;    // [3*H]
static float *buf_ctx_in;     // [2*H]
static float *buf_hid;        // [M]
static float *buf_anc_scores; // [nAnc]
static int32_t *buf_f_slots;  // [maxLen]
static int32_t *buf_b_slots;  // [maxLen]
static float *buf_own_vec;    // [maxLen * P]
static float *buf_own_bias;   // [maxLen]
static float *buf_q_out;      // [maxLen * P]

static float *alloc_f32(int32_t count) {
  return (float *)(uintptr_t)wasm_alloc((uint32_t)count * 4u);
}

static int32_t *alloc_i32(int32_t count) {
  return (int32_t *)(uintptr_t)wasm_alloc((uint32_t)count * 4u);
}

int32_t init_model(int32_t D, int32_t H, int32_t M, int32_t P, int32_t nAnc,
                   int32_t maxNodes, int32_t maxLen) {
  if ((D & 3) || (H & 3) || (M & 3) || (P & 3) || (nAnc & 3)) return 0;
  if (D <= 0 || H <= 0 || M <= 0 || P <= 0 || nAnc <= 0 || maxNodes < 4 || maxLen < 4) return 0;
  heap_top = align16((uint32_t)(uintptr_t)&__heap_base);
  g_D = D; g_H = H; g_M = M; g_P = P; g_nAnc = nAnc;
  g_maxNodes = maxNodes; g_maxLen = maxLen;

  int32_t H3 = 3 * H;
  w_fwd_ih0 = alloc_f32(H3 * D); w_fwd_hh0 = alloc_f32(H3 * H);
  b_fwd_ih0 = alloc_f32(H3);     b_fwd_hh0 = alloc_f32(H3);
  w_fwd_ih1 = alloc_f32(H3 * H); w_fwd_hh1 = alloc_f32(H3 * H);
  b_fwd_ih1 = alloc_f32(H3);     b_fwd_hh1 = alloc_f32(H3);

  w_bwd_ih0 = alloc_f32(H3 * D); w_bwd_hh0 = alloc_f32(H3 * H);
  b_bwd_ih0 = alloc_f32(H3);     b_bwd_hh0 = alloc_f32(H3);
  w_bwd_ih1 = alloc_f32(H3 * H); w_bwd_hh1 = alloc_f32(H3 * H);
  b_bwd_ih1 = alloc_f32(H3);     b_bwd_hh1 = alloc_f32(H3);

  w_fc1 = alloc_f32(M * 2 * H);  b_fc1 = alloc_f32(M);
  w_fc2 = alloc_f32(P * M);      b_fc2 = alloc_f32(P);
  w_anc = alloc_f32(nAnc * P);   b_anc = alloc_f32(nAnc);

  pool_fwd_h0 = alloc_f32(maxNodes * H);
  pool_fwd_h1 = alloc_f32(maxNodes * H);
  pool_bwd_h0 = alloc_f32(maxNodes * H);
  pool_bwd_h1 = alloc_f32(maxNodes * H);

  buf_x = alloc_f32(D);
  buf_zero_h = alloc_f32(H);
  for (int32_t i = 0; i < H; i++) buf_zero_h[i] = 0.0f;
  buf_gates_i = alloc_f32(H3);
  buf_gates_h = alloc_f32(H3);
  buf_ctx_in = alloc_f32(2 * H);
  buf_hid = alloc_f32(M);
  buf_anc_scores = alloc_f32(nAnc);
  buf_f_slots = alloc_i32(maxLen);
  buf_b_slots = alloc_i32(maxLen);
  buf_own_vec = alloc_f32(maxLen * P);
  buf_own_bias = alloc_f32(maxLen);
  buf_q_out = alloc_f32(maxLen * P);
  return 1;
}

// Pointer getters for JS weight/IO marshalling
float *ptr_fwd_wih0(void) { return w_fwd_ih0; }
float *ptr_fwd_whh0(void) { return w_fwd_hh0; }
float *ptr_fwd_bih0(void) { return b_fwd_ih0; }
float *ptr_fwd_bhh0(void) { return b_fwd_hh0; }
float *ptr_fwd_wih1(void) { return w_fwd_ih1; }
float *ptr_fwd_whh1(void) { return w_fwd_hh1; }
float *ptr_fwd_bih1(void) { return b_fwd_ih1; }
float *ptr_fwd_bhh1(void) { return b_fwd_hh1; }
float *ptr_bwd_wih0(void) { return w_bwd_ih0; }
float *ptr_bwd_whh0(void) { return w_bwd_hh0; }
float *ptr_bwd_bih0(void) { return b_bwd_ih0; }
float *ptr_bwd_bhh0(void) { return b_bwd_hh0; }
float *ptr_bwd_wih1(void) { return w_bwd_ih1; }
float *ptr_bwd_whh1(void) { return w_bwd_hh1; }
float *ptr_bwd_bih1(void) { return b_bwd_ih1; }
float *ptr_bwd_bhh1(void) { return b_bwd_hh1; }
float *ptr_fc1_w(void) { return w_fc1; }
float *ptr_fc1_b(void) { return b_fc1; }
float *ptr_fc2_w(void) { return w_fc2; }
float *ptr_fc2_b(void) { return b_fc2; }
float *ptr_anc_w(void) { return w_anc; }
float *ptr_anc_b(void) { return b_anc; }
float *ptr_x(void) { return buf_x; }
int32_t *ptr_f_slots(void) { return buf_f_slots; }
int32_t *ptr_b_slots(void) { return buf_b_slots; }
float *ptr_own_vec(void) { return buf_own_vec; }
float *ptr_own_bias(void) { return buf_own_bias; }
float *ptr_q_out(void) { return buf_q_out; }
int32_t get_max_nodes(void) { return g_maxNodes; }
int32_t get_max_len(void) { return g_maxLen; }

static inline float hsum_f32x4(v128_t v) {
  v128_t t = wasm_f32x4_add(v, wasm_i32x4_shuffle(v, v, 2, 3, 0, 1));
  t = wasm_f32x4_add(t, wasm_i32x4_shuffle(t, t, 1, 0, 3, 2));
  return wasm_f32x4_extract_lane(t, 0);
}

// 4-row blocked SIMD128 matvec: out[r] = bias[r] + dot(W[r], x), rows % 4 == 0, cols % 4 == 0
static void matvec_4row(const float *W, const float *x, const float *bias,
                        float *out, int32_t rows, int32_t cols) {
  for (int32_t r = 0; r < rows; r += 4) {
    const float *w0 = W + (r + 0) * cols;
    const float *w1 = W + (r + 1) * cols;
    const float *w2 = W + (r + 2) * cols;
    const float *w3 = W + (r + 3) * cols;
    v128_t s0 = wasm_f32x4_splat(0.0f);
    v128_t s1 = wasm_f32x4_splat(0.0f);
    v128_t s2 = wasm_f32x4_splat(0.0f);
    v128_t s3 = wasm_f32x4_splat(0.0f);
    for (int32_t c = 0; c < cols; c += 4) {
      v128_t xv = wasm_v128_load(x + c);
      s0 = wasm_f32x4_add(s0, wasm_f32x4_mul(wasm_v128_load(w0 + c), xv));
      s1 = wasm_f32x4_add(s1, wasm_f32x4_mul(wasm_v128_load(w1 + c), xv));
      s2 = wasm_f32x4_add(s2, wasm_f32x4_mul(wasm_v128_load(w2 + c), xv));
      s3 = wasm_f32x4_add(s3, wasm_f32x4_mul(wasm_v128_load(w3 + c), xv));
    }
    out[r + 0] = bias[r + 0] + hsum_f32x4(s0);
    out[r + 1] = bias[r + 1] + hsum_f32x4(s1);
    out[r + 2] = bias[r + 2] + hsum_f32x4(s2);
    out[r + 3] = bias[r + 3] + hsum_f32x4(s3);
  }
}

static inline void gru_layer_step(const float *x, int32_t dIn, const float *hPrev,
                                  float *hOut, int32_t H,
                                  const float *wIH, const float *wHH,
                                  const float *bIH, const float *bHH) {
  int32_t H3 = 3 * H;
  matvec_4row(wIH, x, bIH, buf_gates_i, H3, dIn);
  matvec_4row(wHH, hPrev, bHH, buf_gates_h, H3, H);
  for (int32_t j = 0; j < H; j++) {
    double gi_r = (double)buf_gates_i[j];
    double gh_r = (double)buf_gates_h[j];
    double gi_z = (double)buf_gates_i[H + j];
    double gh_z = (double)buf_gates_h[H + j];
    double gi_n = (double)buf_gates_i[2 * H + j];
    double gh_n = (double)buf_gates_h[2 * H + j];
    double r = sigmoid_d(gi_r + gh_r);
    double z = sigmoid_d(gi_z + gh_z);
    double n = tanh_d(gi_n + r * gh_n);
    hOut[j] = (float)((1.0 - z) * n + z * (double)hPrev[j]);
  }
}

// Run 2-layer GRU step for dir (0=fwd, 1=bwd) from parentSlot (-1 for zero init, e.g. BOS/EOS -> slot 0)
// using input feature vector in buf_x[0..D-1], writing to childSlot.
void trie_step(int32_t dir, int32_t parentSlot, int32_t childSlot) {
  const int32_t D = g_D, H = g_H;
  if (childSlot < 0 || childSlot >= g_maxNodes) return;
  if (dir == 0) {
    const float *h0_in = parentSlot < 0 ? buf_zero_h : (pool_fwd_h0 + parentSlot * H);
    const float *h1_in = parentSlot < 0 ? buf_zero_h : (pool_fwd_h1 + parentSlot * H);
    float *h0_out = pool_fwd_h0 + childSlot * H;
    float *h1_out = pool_fwd_h1 + childSlot * H;
    gru_layer_step(buf_x, D, h0_in, h0_out, H, w_fwd_ih0, w_fwd_hh0, b_fwd_ih0, b_fwd_hh0);
    gru_layer_step(h0_out, H, h1_in, h1_out, H, w_fwd_ih1, w_fwd_hh1, b_fwd_ih1, b_fwd_hh1);
  } else {
    const float *h0_in = parentSlot < 0 ? buf_zero_h : (pool_bwd_h0 + parentSlot * H);
    const float *h1_in = parentSlot < 0 ? buf_zero_h : (pool_bwd_h1 + parentSlot * H);
    float *h0_out = pool_bwd_h0 + childSlot * H;
    float *h1_out = pool_bwd_h1 + childSlot * H;
    gru_layer_step(buf_x, D, h0_in, h0_out, H, w_bwd_ih0, w_bwd_hh0, b_bwd_ih0, b_bwd_hh0);
    gru_layer_step(h0_out, H, h1_in, h1_out, H, w_bwd_ih1, w_bwd_hh1, b_bwd_ih1, b_bwd_hh1);
  }
}

// Compute Cloze queries q_out[0..L-1][P] from (f_slots[i], b_slots[i]).
// If scoreGen != 0, also computes general cloze log-prob vs all nAnc anchors using own_vec & own_bias!
double ctx_and_anchors(int32_t L, int32_t scoreGen) {
  const int32_t H = g_H, M = g_M, P = g_P, nAnc = g_nAnc;
  const int32_t H2 = 2 * H;
  double genLogP = 0.0;
  for (int32_t i = 0; i < L; i++) {
    const float *f1 = pool_fwd_h1 + buf_f_slots[i] * H;
    const float *b1 = pool_bwd_h1 + buf_b_slots[i] * H;
    for (int32_t j = 0; j < H; j += 4) {
      wasm_v128_store(buf_ctx_in + j, wasm_v128_load(f1 + j));
      wasm_v128_store(buf_ctx_in + H + j, wasm_v128_load(b1 + j));
    }
    matvec_4row(w_fc1, buf_ctx_in, b_fc1, buf_hid, M, H2);
    for (int32_t m = 0; m < M; m++) buf_hid[m] = (float)tanh_d((double)buf_hid[m]);
    float *qi = buf_q_out + i * P;
    matvec_4row(w_fc2, buf_hid, b_fc2, qi, P, M);

    if (scoreGen) {
      const float *ov = buf_own_vec + i * P;
      v128_t od = wasm_f32x4_splat(0.0f);
      for (int32_t p = 0; p < P; p += 4) {
        od = wasm_f32x4_add(od, wasm_f32x4_mul(wasm_v128_load(qi + p), wasm_v128_load(ov + p)));
      }
      double ownS = (double)buf_own_bias[i] + (double)hsum_f32x4(od);
      matvec_4row(w_anc, qi, b_anc, buf_anc_scores, nAnc, P);
      double maxA = ownS;
      for (int32_t a = 0; a < nAnc; a++) {
        double s = (double)buf_anc_scores[a];
        if (s > maxA) maxA = s;
      }
      double sumA = exp_d(ownS - maxA);
      for (int32_t a = 0; a < nAnc; a++) {
        sumA += exp_d((double)buf_anc_scores[a] - maxA);
      }
      genLogP += ownS - (maxA + log_d(sumA));
    }
  }
  return genLogP;
}
