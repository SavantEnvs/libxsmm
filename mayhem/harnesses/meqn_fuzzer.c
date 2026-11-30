/*
 * Fuzz the matrix-equation builder: libxsmm_meqn_create / push_back_{arg,unary,binary,ternary}_op,
 * shape inference + exec planning (libxsmm_matrixeqn.c), the equation JIT (generator_matequation*.c)
 * and the generated kernel. The input is decoded into one prefix-order equation tree; when
 * libxsmm_dispatch_meqn returns a kernel it is executed on buffers sized from the declared shapes.
 *
 * libxsmm has no API to free an equation (LIBXSMM_MAX_EQN_COUNT slots per process, and kernels are
 * cached by equation index), and the reference path exit()s on unsupported ops, so each input runs in
 * a fresh process: built with afl-clang-fast against the run-once driver, fuzzed as an AFL file target.
 */
#include "fuzz_common.h"
#include <stdio.h>
#include <stdlib.h>

#define MAX_NODES 16
#define MAX_ARGS 16
#define SCRATCH (1 << 16)
/* Every matrix buffer (argument primaries, the output) is BIG: shapes are bounded (m, n <= 33,
 * ld < m + 8 or max(m,n) + 8), so any access the declared shapes allow (transposes, VNNI layouts,
 * reductions, 8-byte types) stays inside; only an access past what any shape permits overflows. */
#define BIG (1 << 17)
#define NOPBUF 4

static void* zalloc(size_t n) { void* p = calloc(1, n ? n : 1); return p; }
/* Leading dimensions follow libxsmm's column-major BLAS convention: ld >= m (a "tight" ld is m,
 * documentation/libxsmm_mm.md). libxsmm does not validate it and its reference path sizes scratch
 * from ld (e.g. libxsmm_elementwise_reduce_kernel), so ld < m is a caller error, not a finding. */
static libxsmm_blasint fz_ld(fz* f, libxsmm_blasint min_ld) {
  return LIBXSMM_MAX(min_ld, 0) + (libxsmm_blasint)(fz_u8(f) % 8);
}

int libxsmm_fuzz_one(const uint8_t* data, size_t size);
int libxsmm_fuzz_one(const uint8_t* data, size_t size) {
  fz f = { data, size };
  libxsmm_blasint idx, nargs = 0, pending = 1, nodes = 0;
  void* bufs[MAX_ARGS][3];
  libxsmm_matrix_arg args[MAX_ARGS];
  libxsmm_matrix_op_arg ops[MAX_NODES];
  libxsmm_meqn_arg_shape out_shape;
  libxsmm_meqn_function kernel;
  void *out0, *out1, *opbuf[NOPBUF];
  libxsmm_blasint nops = 0, j, maxdim = 0;
  libxsmm_blasint i;
  const libxsmm_matrix_arg_attributes attr = libxsmm_create_matrix_arg_attributes(
    LIBXSMM_MATRIX_ARG_TYPE_SINGULAR, LIBXSMM_MATRIX_ARG_SET_TYPE_NONE, 0, 0);

  if (size < 4) return -1;
  libxsmm_init();
  idx = libxsmm_meqn_create();
  if (idx < 0) return 0;

  memset(bufs, 0, sizeof(bufs));
  memset(args, 0, sizeof(args));
  memset(ops, 0, sizeof(ops));
  /* Op arguments (alpha for ELU/leaky-ReLU, scale, the DUMP target, ...) are caller-provided: every op
   * node gets its own ops[] slot (op_arg_pos), pointing at buffers filled with 1.0f. */
  for (i = 0; i < NOPBUF; ++i) {
    opbuf[i] = zalloc(BIG);
    for (j = 0; j < (libxsmm_blasint)(BIG / sizeof(float)); ++j) ((float*)opbuf[i])[j] = 1.0f;
  }
  for (i = 0; i < MAX_NODES; ++i) {
    ops[i].primary = opbuf[0]; ops[i].secondary = opbuf[1]; ops[i].tertiary = opbuf[2]; ops[i].quaternary = opbuf[3];
  }
  while (pending > 0) {
    const uint8_t tok = fz_u8(&f);
    int kind = tok % 4; /* 0 arg, 1 unary, 2 binary, 3 ternary */
    /* the root must be an operator: libxsmm_meqn_add_node rejects an ARG at the root
     * ("at this position we cannot add an op!") */
    if (nodes == 0 && kind == 0) kind = 1 + tok % 3;
    if (nodes + pending >= MAX_NODES || nargs + pending >= MAX_ARGS || f.n == 0) kind = 0;
    ++nodes;
    if (kind == 0) {
      const libxsmm_blasint m = (libxsmm_blasint)(fz_u8(&f) % 34) - 1;   /* -1 .. 32 */
      const libxsmm_blasint n = (libxsmm_blasint)(fz_u8(&f) % 34) - 1;
      const libxsmm_blasint ld = fz_ld(&f, m);
      const libxsmm_datatype dt = fz_type(&f);
      const libxsmm_meqn_arg_shape shape = libxsmm_create_meqn_arg_shape(m, n, ld, dt);
      maxdim = LIBXSMM_MAX(maxdim, LIBXSMM_MAX(m, n));
      /* primary: BIG covers the declared shape at 8 bytes/elem; secondary/tertiary are zeroed
       * side buffers (gather indices, masks) */
      bufs[nargs][0] = zalloc(BIG);
      bufs[nargs][1] = zalloc(SCRATCH);
      bufs[nargs][2] = zalloc(SCRATCH);
      args[nargs].primary = bufs[nargs][0];
      args[nargs].secondary = bufs[nargs][1];
      args[nargs].tertiary = bufs[nargs][2];
      args[nargs].quaternary = bufs[nargs][1];
      args[nargs].quinary = bufs[nargs][2];
      args[nargs].senary = bufs[nargs][1];
      libxsmm_meqn_push_back_arg(libxsmm_create_meqn_arg_metadata(idx, nargs), shape, attr);
      ++nargs;
      --pending;
    } else {
      const libxsmm_datatype dt = fz_type(&f);
      const libxsmm_bitfield flags = fz_u16(&f);
      const libxsmm_meqn_op_metadata md = libxsmm_create_meqn_op_metadata(idx, nops++); /* < MAX_NODES */
      if (kind == 1) libxsmm_meqn_push_back_unary_op(md, (libxsmm_meltw_unary_type)(fz_u8(&f) % 78), dt, flags);
      else if (kind == 2) libxsmm_meqn_push_back_binary_op(md, (libxsmm_meltw_binary_type)(fz_u8(&f) % 34), dt, flags);
      else libxsmm_meqn_push_back_ternary_op(md, (libxsmm_meltw_ternary_type)(fz_u8(&f) % 21), dt, flags);
      pending += kind - 1;
    }
  }

  {
    const libxsmm_blasint om = (libxsmm_blasint)(fz_u8(&f) % 33), on = (libxsmm_blasint)(fz_u8(&f) % 33);
    /* The output must hold the equation's result. Its shape is inferred from the tree (a reduce keeps
     * its input's m, a transform swaps m and n, a broadcast takes the larger operand), and libxsmm
     * neither checks the caller's output shape against it nor sizes its reference scratch from
     * anything but the output ld (libxsmm_elementwise_reduce_kernel: result_size = ld_out, written
     * for i < m of the input). No result dimension exceeds the largest argument dimension, so the
     * output ld is floored at max(om, on, every argument's m and n). */
    const libxsmm_blasint old = fz_ld(&f, LIBXSMM_MAX(maxdim, LIBXSMM_MAX(om, on)));
    out_shape = libxsmm_create_meqn_arg_shape(om, on, old, fz_type(&f));
  }
  if (fz_u8(&f) & 1) { libxsmm_meqn_tree_print(idx); libxsmm_meqn_rpn_print(idx); }
  kernel = libxsmm_dispatch_meqn(idx, out_shape);
  if (kernel != NULL) {
    libxsmm_meqn_param param;
    out0 = zalloc(BIG);
    out1 = zalloc(SCRATCH);
    memset(&param, 0, sizeof(param));
    param.ops_args = ops;
    param.inputs = args;
    param.output.primary = out0;
    param.output.secondary = out1;
    param.output.tertiary = out1;
    param.output.quaternary = out1;
    param.output.quinary = out1;
    param.output.senary = out1;
    kernel(&param);
    free(out0); free(out1);
  }
  for (i = 0; i < nargs; ++i) { free(bufs[i][0]); free(bufs[i][1]); free(bufs[i][2]); }
  for (i = 0; i < NOPBUF; ++i) free(opbuf[i]);
  return 0;
}
