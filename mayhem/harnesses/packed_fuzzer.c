/*
 * Fuzz the packed (SOA) and sparse GEMM generators: libxsmm_create_packed_gemm / _ac_rm / _bc_rm,
 * libxsmm_create_packed_spgemm_csr / _csc and libxsmm_create_spgemm_csr_areg
 * (generator_packed_gemm*.c, generator_packed_spgemm_*.c, generator_spgemm*.c). The input picks
 * the variant, shape (m,n,k <= 24, ld < 32), BETA_0, packed width (<= 16) and a well-formed sparse
 * structure (monotone row/column pointers, indices below min(m,n,k)) whose values come from the input.
 * Created kernels run on zeroed dense buffers larger than any declared [row][col][packed] matrix and
 * are released. One input per process (AFL file target, see afl_main.c).
 */
#include "fuzz_common.h"
#include <stdlib.h>

#define BUF (1 << 20)
#define MAXR 33

int libxsmm_fuzz_one(const uint8_t* data, size_t size);
int libxsmm_fuzz_one(const uint8_t* data, size_t size) {
  fz f = { data, size };
  unsigned int ptr[MAXR + 1], idx[MAXR * 8];
  double vals[MAXR * 8];
  libxsmm_blasint m, n, k, lda, ldb, ldc, pw, mn;
  libxsmm_datatype t;
  libxsmm_bitfield flags;
  libxsmm_gemm_shape shape;
  libxsmm_gemmfunction kern = NULL;
  unsigned int r, nnz = 0, rows;
  uint8_t variant;
  void *A, *B, *C;
  if (size < 12) return -1;
  libxsmm_init();
  variant = fz_u8(&f) % 6;
  m = 1 + fz_u8(&f) % 24; n = 1 + fz_u8(&f) % 24; k = 1 + fz_u8(&f) % 24;
  lda = fz_u8(&f) % 32; ldb = fz_u8(&f) % 32; ldc = fz_u8(&f) % 32;
  pw = 1 + fz_u8(&f) % 16;
  t = (fz_u8(&f) & 1) ? LIBXSMM_DATATYPE_F64 : LIBXSMM_DATATYPE_F32;
  /* the packed/sparse creators are used with NN layout and an optional BETA_0 only
   * (samples/xgemm_packed, samples/xgemm_norm_packed, samples/xgemm_sparse) */
  flags = (fz_u16(&f) & 1) ? LIBXSMM_GEMM_FLAG_BETA_0 : LIBXSMM_GEMM_FLAG_NONE;
  shape = libxsmm_create_gemm_shape(m, n, k, lda, ldb, ldc, t, t, t, t);
  /* sparse structure over rows = max(m,n,k), up to 8 entries per row, indices < min(m,n,k) */
  mn = LIBXSMM_MIN(m, LIBXSMM_MIN(n, k));
  rows = (unsigned int)LIBXSMM_MAX(m, LIBXSMM_MAX(n, k));
  ptr[0] = 0;
  for (r = 0; r < rows; ++r) {
    const unsigned int cnt = fz_u8(&f) % 9;
    unsigned int j, col = 0;
    for (j = 0; j < cnt && col < (unsigned int)mn; ++j) {
      col += fz_u8(&f) % 3;              /* strictly increasing column indices */
      if (col >= (unsigned int)mn) break;
      idx[nnz] = col; vals[nnz] = (double)((int)fz_u8(&f) - 128) / 8.0; ++nnz; ++col;
    }
    ptr[r + 1] = nnz;
  }
  {
    float valsf[MAXR * 8];
    const void* v = vals;
    unsigned int j;
    if (t == LIBXSMM_DATATYPE_F32) { for (j = 0; j < nnz; ++j) valsf[j] = (float)vals[j]; v = valsf; }
    switch (variant) {
      case 0: kern = libxsmm_create_packed_gemm(shape, flags, LIBXSMM_GEMM_PREFETCH_NONE, pw); break;
      case 1: kern = libxsmm_create_packed_gemm_ac_rm(shape, flags, LIBXSMM_GEMM_PREFETCH_NONE, pw); break;
      case 2: kern = libxsmm_create_packed_gemm_bc_rm(shape, flags, LIBXSMM_GEMM_PREFETCH_NONE, pw); break;
      case 3: kern = libxsmm_create_packed_spgemm_csr(shape, flags, LIBXSMM_GEMM_PREFETCH_NONE, pw, ptr, idx, v); break;
      case 4: kern = libxsmm_create_packed_spgemm_csc(shape, flags, LIBXSMM_GEMM_PREFETCH_NONE, pw, ptr, idx, v); break;
      default: kern = libxsmm_create_spgemm_csr_areg(shape, flags, LIBXSMM_GEMM_PREFETCH_NONE, n, ptr, idx, vals); break;
    }
  }
  if (kern != NULL) {
    libxsmm_gemm_param p;
    A = calloc(1, BUF); B = calloc(1, BUF); C = calloc(1, BUF);
    memset(&p, 0, sizeof(p));
    p.a.primary = A; p.b.primary = B; p.c.primary = C;
    kern(&p);
    libxsmm_release_kernel((const void*)kern);
    free(A); free(B); free(C);
  }
  return 0;
}
