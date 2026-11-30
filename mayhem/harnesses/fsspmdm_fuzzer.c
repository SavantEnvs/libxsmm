/*
 * Fuzz the fixed-sparsity sparse x dense multiply (src/libxsmm_fsspmdm.c): libxsmm_fsspmdm_create
 * scans a dense A for its sparsity, builds CSR, picks and JITs a sparse or dense kernel; then
 * libxsmm_fsspmdm_execute runs it on B and C and libxsmm_fsspmdm_destroy frees the handle.
 * A is M x K (lda), B is K x N (ldb), C is M x N (ldc), all row-major and allocated at exactly the
 * declared size (C 64-byte aligned, as the NTS-hint store path requires). One input per process (AFL file target, see afl_main.c).
 */
#include "fuzz_common.h"
#include <libxsmm_fsspmdm.h>
#include <stdlib.h>

int libxsmm_fuzz_one(const uint8_t* data, size_t size);
int libxsmm_fuzz_one(const uint8_t* data, size_t size) {
  fz f = { data, size };
  libxsmm_blasint M, N, K, lda, ldb, ldc, i;
  int dbl, c_is_nt;
  size_t es;
  void *A, *B, *C;
  double alpha_d, beta_d; float alpha_s, beta_s;
  libxsmm_fsspmdm* h;
  if (size < 10) return -1;
  libxsmm_init();
  dbl = fz_u8(&f) & 1;
  M = 1 + fz_u8(&f) % 32; N = 1 + fz_u8(&f) % 64; K = 1 + fz_u8(&f) % 32;
  lda = K + fz_u8(&f) % 4; ldb = N + fz_u8(&f) % 4; ldc = N + fz_u8(&f) % 4;
  c_is_nt = fz_u8(&f) & 1;
  alpha_d = (double)((int)fz_u8(&f) - 128) / 16.0; beta_d = (fz_u8(&f) & 1) ? 1.0 : 0.0;
  alpha_s = (float)alpha_d; beta_s = (float)beta_d;
  es = dbl ? sizeof(double) : sizeof(float);
  A = calloc((size_t)M * lda, es); B = calloc((size_t)K * ldb, es);
  /* c_is_nt sets LIBXSMM_GEMM_FLAG_ALIGN_C_NTS_HINT, documented as "Aligned C matrix, but using NTS
   * Hint when storing" (include/libxsmm_typedefs.h): the caller provides a vector-aligned C. */
  C = aligned_alloc(64, ((size_t)M * ldc * es + 63) & ~(size_t)63);
  memset(C, 0, (size_t)M * ldc * es);
  /* mostly-zero A: the sparsity pattern is the interesting input */
  for (i = 0; i < M * lda; ++i) {
    const uint8_t v = fz_u8(&f);
    const double x = (v < 160) ? 0.0 : (double)(v - 192) / 4.0;
    if (dbl) ((double*)A)[i] = x; else ((float*)A)[i] = (float)x;
  }
  for (i = 0; i < K * ldb; ++i) { if (dbl) ((double*)B)[i] = (double)(i % 7); else ((float*)B)[i] = (float)(i % 7); }
  h = libxsmm_fsspmdm_create(dbl ? LIBXSMM_DATATYPE_F64 : LIBXSMM_DATATYPE_F32, M, N, K, lda, ldb, ldc,
    dbl ? (const void*)&alpha_d : (const void*)&alpha_s, dbl ? (const void*)&beta_d : (const void*)&beta_s,
    A, c_is_nt, NULL);
  if (h != NULL) {
    libxsmm_fsspmdm_execute(h, B, C);
    libxsmm_fsspmdm_destroy(h);
  }
  free(A); free(B); free(C);
  return 0;
}
