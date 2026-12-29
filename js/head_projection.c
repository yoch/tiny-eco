#include <wasm_simd128.h>

#ifndef HEAD_D
#define HEAD_D 160
#endif

#ifndef HEAD_J
#define HEAD_J 192
#endif

#ifndef HEAD_V
#define HEAD_V 256
#endif

#ifndef HEAD_K
#define HEAD_K 16
#endif

#define HEAD_ABI_VERSION 2

_Static_assert((HEAD_J % 8) == 0, "HEAD_J must be a multiple of 8");
_Static_assert((HEAD_K % 4) == 0, "HEAD_K must be a multiple of 4");

enum { D = HEAD_D, J = HEAD_J, V = HEAD_V, K = HEAD_K };
static double encoder[D][J], bias[J], output_weights[V][J], shortlisted[J][K],
    projected[J], logits[K];
static float acoustic[D], hidden[J];
static unsigned int ids[K];

unsigned int abi_version(void) { return HEAD_ABI_VERSION; }
unsigned int row_size(void) { return D; }
unsigned int hidden_size(void) { return J; }
unsigned int vocab_size(void) { return V; }
unsigned int shortlist_cap(void) { return K; }

double *enc_ptr(void) { return &encoder[0][0]; }
double *bias_ptr(void) { return bias; }
double *out_ptr(void) { return &output_weights[0][0]; }
double *projected_ptr(void) { return projected; }
double *logits_ptr(void) { return logits; }
float *acoustic_ptr(void) { return acoustic; }
float *hidden_ptr(void) { return hidden; }
unsigned int *ids_ptr(void) { return ids; }

// Each SIMD lane is a separate output. The inner accumulation order matches
// JavaScript Number arithmetic (binary64, no FMA contraction).
void acoustic_projection(void) {
  for (int j = 0; j < J; j += 8) {
    v128_t s0 = wasm_v128_load(bias + j), s1 = wasm_v128_load(bias + j + 2);
    v128_t s2 = wasm_v128_load(bias + j + 4), s3 = wasm_v128_load(bias + j + 6);
    for (int c = 0; c < D; ++c) {
      const v128_t v = wasm_f64x2_splat(acoustic[c]);
      const double *w = encoder[c] + j;
      s0 = wasm_f64x2_add(s0, wasm_f64x2_mul(wasm_v128_load(w), v));
      s1 = wasm_f64x2_add(s1, wasm_f64x2_mul(wasm_v128_load(w + 2), v));
      s2 = wasm_f64x2_add(s2, wasm_f64x2_mul(wasm_v128_load(w + 4), v));
      s3 = wasm_f64x2_add(s3, wasm_f64x2_mul(wasm_v128_load(w + 6), v));
    }
    wasm_v128_store(projected + j, s0);
    wasm_v128_store(projected + j + 2, s1);
    wasm_v128_store(projected + j + 4, s2);
    wasm_v128_store(projected + j + 6, s3);
  }
}

void gather(unsigned int n) {
  if (n > K) n = K;
  for (unsigned int i = 0; i < n; ++i) {
    unsigned int id = ids[i];
    if (id >= V) continue;
    const double *w = output_weights[id];
    for (int j = 0; j < J; ++j)
      shortlisted[j][i] = w[j];
  }
}

void piece_projection(unsigned int n) {
  if (n > K) n = K;
  for (unsigned int i = 0; i < n; i += 4) {
    v128_t s0 = wasm_v128_load(logits + i), s1 = wasm_v128_load(logits + i + 2);
    for (int j = 0; j < J; ++j) {
      const v128_t v = wasm_f64x2_splat(hidden[j]);
      s0 = wasm_f64x2_add(
          s0, wasm_f64x2_mul(wasm_v128_load(shortlisted[j] + i), v));
      s1 = wasm_f64x2_add(
          s1, wasm_f64x2_mul(wasm_v128_load(shortlisted[j] + i + 2), v));
    }
    wasm_v128_store(logits + i, s0);
    wasm_v128_store(logits + i + 2, s1);
  }
}
