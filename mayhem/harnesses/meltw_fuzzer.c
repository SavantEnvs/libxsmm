/*
 * Fuzz the element-wise TPP dispatch: libxsmm_dispatch_meltw_{unary,binary,ternary} (descriptor
 * init in libxsmm_generator.c, generator_mateltwise*.c JIT) and run the returned kernel.
 * Shapes are bounded (m,n <= 32, m <= ld < m+16) and every operand points at a zeroed buffer far larger
 * than any such matrix (so zeroed gather/scatter indices stay in range); kernels stay cached in the
 * registry. The reference path exit()s on unsupported ops, so each input runs in a fresh process:
 * built with afl-clang-fast against the run-once driver, fuzzed as an AFL file-input target.
 */
#include "fuzz_common.h"
#include <stdlib.h>

#define BUF (1 << 17)
static void* bufs[8];

int libxsmm_fuzz_init(int* argc, char*** argv);
int libxsmm_fuzz_init(int* argc, char*** argv) {
  int i;
  (void)argc; (void)argv;
  libxsmm_init();
  for (i = 0; i < 8; ++i) bufs[i] = malloc(BUF);
  return 0;
}

static void set_arg(libxsmm_matrix_arg* a, int base) {
  a->primary = bufs[base % 8]; a->secondary = bufs[(base + 1) % 8]; a->tertiary = bufs[(base + 2) % 8];
  a->quaternary = bufs[(base + 3) % 8]; a->quinary = bufs[(base + 5) % 8]; a->senary = bufs[(base + 6) % 8];
}

int libxsmm_fuzz_one(const uint8_t* data, size_t size) {
  fz f = { data, size };
  uint8_t which;
  libxsmm_blasint m, n, ld0, ld1, ld2, ldo;
  libxsmm_datatype t0, t1, t2, to, tc;
  libxsmm_bitfield flags;
  int i;
  if (size < 12) return -1;
  for (i = 0; i < 8; ++i) memset(bufs[i], 0, BUF);
  which = fz_u8(&f) % 3;
  m = fz_u8(&f) % 33; n = fz_u8(&f) % 33;
  /* Leading dimensions follow libxsmm's column-major BLAS convention, ld >= m (a "tight" ld is m,
   * documentation/libxsmm_mm.md); the output's also bounds a transposed (n x m) result, so it is at
   * least max(m, n). libxsmm does not validate this and its reference path sizes scratch from ldo
   * (libxsmm_elementwise_reduce_kernel), so ld < m is a caller error, not a finding. */
  ld0 = m + fz_u8(&f) % 16; ld1 = m + fz_u8(&f) % 16; ld2 = m + fz_u8(&f) % 16;
  ldo = LIBXSMM_MAX(m, n) + fz_u8(&f) % 16;
  t0 = fz_type(&f); t1 = fz_type(&f); t2 = fz_type(&f); to = fz_type(&f); tc = fz_type(&f);
  flags = fz_u32(&f);
  if (which == 0) {
    const libxsmm_meltw_unary_type ty = (libxsmm_meltw_unary_type)(fz_u8(&f) % 78);
    libxsmm_meltwfunction_unary k = libxsmm_dispatch_meltw_unary(ty,
      libxsmm_create_meltw_unary_shape(m, n, ld0, ldo, t0, to, tc), flags);
    if (k) {
      libxsmm_meltw_unary_param p; memset(&p, 0, sizeof(p));
      set_arg(&p.in, 0); set_arg(&p.out, 4);
      p.op.primary = bufs[7]; p.op.secondary = bufs[6]; p.op.tertiary = bufs[5]; p.op.quaternary = bufs[3];
      k(&p);
    }
  } else if (which == 1) {
    const libxsmm_meltw_binary_type ty = (libxsmm_meltw_binary_type)(fz_u8(&f) % 34);
    libxsmm_meltwfunction_binary k = libxsmm_dispatch_meltw_binary(ty,
      libxsmm_create_meltw_binary_shape(m, n, ld0, ld1, ldo, t0, t1, to, tc), flags);
    if (k) {
      libxsmm_meltw_binary_param p; memset(&p, 0, sizeof(p));
      set_arg(&p.in0, 0); set_arg(&p.in1, 2); set_arg(&p.out, 4);
      p.op.primary = bufs[7]; p.op.secondary = bufs[6]; p.op.tertiary = bufs[5]; p.op.quaternary = bufs[3];
      k(&p);
    }
  } else {
    const libxsmm_meltw_ternary_type ty = (libxsmm_meltw_ternary_type)(fz_u8(&f) % 21);
    libxsmm_meltwfunction_ternary k = libxsmm_dispatch_meltw_ternary(ty,
      libxsmm_create_meltw_ternary_shape(m, n, ld0, ld1, ld2, ldo, t0, t1, t2, to, tc), flags);
    if (k) {
      libxsmm_meltw_ternary_param p; memset(&p, 0, sizeof(p));
      set_arg(&p.in0, 0); set_arg(&p.in1, 1); set_arg(&p.in2, 2); set_arg(&p.out, 4);
      p.op.primary = bufs[7]; p.op.secondary = bufs[6]; p.op.tertiary = bufs[5]; p.op.quaternary = bufs[3];
      k(&p);
    }
  }
  return 0;
}
