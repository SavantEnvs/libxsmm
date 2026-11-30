/*
 * Fuzz GEMM / BRGEMM dispatch: libxsmm_dispatch_gemm / libxsmm_dispatch_brgemm (gemm descriptor
 * init, generator_gemm*.c microkernels) and run the returned kernel on zeroed A/B/C buffers far
 * larger than any shape the input can declare (m,n,k <= 32, ld < 40, batch <= 4). Every pointer
 * slot of the param struct points at a zeroed scratch buffer. The reference path exit()s on
 * unsupported combinations, so each input runs in a fresh process (AFL file-input target).
 */
#include "fuzz_common.h"
#include <stdlib.h>

#define BUF (1 << 18)
static void *A, *B, *C, *S;

int libxsmm_fuzz_init(int* argc, char*** argv);
int libxsmm_fuzz_init(int* argc, char*** argv) {
  (void)argc; (void)argv;
  libxsmm_init();
  A = malloc(BUF); B = malloc(BUF); C = malloc(BUF); S = malloc(BUF);
  return 0;
}

int libxsmm_fuzz_one(const uint8_t* data, size_t size) {
  fz f = { data, size };
  libxsmm_blasint m, n, k, lda, ldb, ldc;
  libxsmm_datatype ta, tb, tc, to;
  libxsmm_bitfield flags, pf;
  libxsmm_gemm_shape shape;
  libxsmm_gemmfunction kern;
  uint8_t mode;
  unsigned long long count = 1;
  if (size < 14) return -1;
  memset(A, 0, BUF); memset(B, 0, BUF); memset(C, 0, BUF); memset(S, 0, BUF);
  mode = fz_u8(&f);
  m = fz_u8(&f) % 33; n = fz_u8(&f) % 33; k = fz_u8(&f) % 33;
  lda = fz_u8(&f) % 8; ldb = fz_u8(&f) % 8; ldc = fz_u8(&f) % 8;
  /* A and B carry real element types; IMPLICIT is only meaningful for the compute/output type */
  ta = fz_in_type(&f); tb = fz_in_type(&f); to = fz_type(&f); tc = fz_type(&f);
  flags = fz_u32(&f) & FZ_GEMM_FLAG_MASK;
  /* Leading dimensions follow the column-major BLAS convention libxsmm documents
   * (documentation/libxsmm_mm.md): lda >= rows of op(A) as stored (m, or k when A is transposed),
   * ldb >= k (n when B is transposed), ldc >= m. libxsmm does not validate this and its reference
   * path sizes its own scratch from ld (libxsmm_ref_allocate_c_vnni_scratch: ldc * n), so ld < m is
   * a caller error, not a finding. The input picks the padding (0..7) on top of the minimum. */
  lda += (flags & LIBXSMM_GEMM_FLAG_TRANS_A) ? k : m;
  ldb += (flags & LIBXSMM_GEMM_FLAG_TRANS_B) ? n : k;
  ldc += m;
  pf = (fz_u8(&f) & 1) ? LIBXSMM_GEMM_PREFETCH_NONE : (libxsmm_bitfield)fz_u8(&f);
  shape = libxsmm_create_gemm_shape(m, n, k, lda, ldb, ldc, ta, tb, to, tc);
  if ((mode & 1) == 0) {
    kern = libxsmm_dispatch_gemm(shape, flags, pf);
  } else {
    /* batch-reduce STRIDE: batch members 8 KiB apart; ADDRESS/OFFSET get arrays of A/B pointers */
    static const libxsmm_gemm_batch_reduce_type br[] = {
      LIBXSMM_GEMM_BATCH_REDUCE_NONE, LIBXSMM_GEMM_BATCH_REDUCE_ADDRESS,
      LIBXSMM_GEMM_BATCH_REDUCE_OFFSET, LIBXSMM_GEMM_BATCH_REDUCE_STRIDE };
    const libxsmm_gemm_batch_reduce_type brt = br[(mode >> 1) % 4];
    kern = libxsmm_dispatch_brgemm(shape, flags, pf,
      libxsmm_create_gemm_batch_reduce_config(brt, 8192, 8192, (unsigned char)(fz_u8(&f) % 5)));
    count = 1 + (mode >> 3) % 4;
  }
  if (kern) {
    static const void* aptr[4]; static const void* bptr[4];
    static unsigned long long aoff[4], boff[4];
    libxsmm_gemm_param p;
    unsigned long long i;
    memset(&p, 0, sizeof(p));
    for (i = 0; i < 4; ++i) {
      aptr[i] = (char*)A + i * 8192; bptr[i] = (char*)B + i * 8192;
      aoff[i] = i * 8192; boff[i] = i * 8192;
    }
    p.a.primary = A; p.b.primary = B; p.c.primary = C;
    p.a.secondary = p.a.tertiary = p.a.quaternary = p.a.quinary = p.a.senary = S;
    p.b.secondary = p.b.tertiary = p.b.quaternary = p.b.quinary = p.b.senary = S;
    p.c.secondary = p.c.tertiary = p.c.quaternary = p.c.quinary = p.c.senary = S;
    p.op.primary = p.op.secondary = p.op.quaternary = S;
    if (mode & 1) {
      const int brt = (mode >> 1) % 4;
      if (brt == 1) { p.a.primary = (void*)aptr; p.b.primary = (void*)bptr; }
      else if (brt == 2) { p.a.secondary = aoff; p.b.secondary = boff; }
    }
    p.op.tertiary = &count;
    kern(&p);
  }
  return 0;
}
