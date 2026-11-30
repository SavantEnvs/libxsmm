/*
 * Known-answer checks for the code the fuzz targets reach (GEMM JIT, element-wise TPPs, matrix
 * equations, string/hash utilities). Prints one "name value" line per check; mayhem/test.sh diffs
 * the output against mayhem/selftest.expected, so a no-op library fails the oracle.
 */
#include <libxsmm.h>
#include <stdio.h>
#include <string.h>

static double sum(const float* x, int n) { double s = 0; int i; for (i = 0; i < n; ++i) s += x[i]; return s; }

int main(void) {
  float a[16], b[16], c[16], o[16];
  int i;
  libxsmm_init();
  for (i = 0; i < 16; ++i) { a[i] = (float)(i + 1); b[i] = (float)(16 - i); c[i] = 0; o[i] = 0; }
  { /* C = A*B, 4x4 */
    libxsmm_gemmfunction k = libxsmm_dispatch_gemm(libxsmm_create_gemm_shape(4, 4, 4, 4, 4, 4,
      LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32),
      LIBXSMM_GEMM_FLAG_BETA_0, LIBXSMM_GEMM_PREFETCH_NONE);
    libxsmm_gemm_param p; memset(&p, 0, sizeof(p));
    if (k) { p.a.primary = a; p.b.primary = b; p.c.primary = c; k(&p); }
    printf("gemm %s %.1f %.1f %.1f\n", k ? "jit" : "null", c[0], c[5], sum(c, 16));
  }
  { /* out = in^2 */
    libxsmm_meltwfunction_unary k = libxsmm_dispatch_meltw_unary(LIBXSMM_MELTW_TYPE_UNARY_X2,
      libxsmm_create_meltw_unary_shape(4, 4, 4, 4, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32),
      LIBXSMM_MELTW_FLAG_UNARY_NONE);
    libxsmm_meltw_unary_param p; memset(&p, 0, sizeof(p));
    if (k) { p.in.primary = a; p.out.primary = o; k(&p); }
    printf("unary_x2 %s %.1f %.1f\n", k ? "jit" : "null", o[3], sum(o, 16));
  }
  { /* out = a + b */
    libxsmm_meltwfunction_binary k = libxsmm_dispatch_meltw_binary(LIBXSMM_MELTW_TYPE_BINARY_ADD,
      libxsmm_create_meltw_binary_shape(4, 4, 4, 4, 4, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32),
      LIBXSMM_MELTW_FLAG_BINARY_NONE);
    libxsmm_meltw_binary_param p; memset(&p, 0, sizeof(p));
    memset(o, 0, sizeof(o));
    if (k) { p.in0.primary = a; p.in1.primary = b; p.out.primary = o; k(&p); }
    printf("binary_add %s %.1f %.1f\n", k ? "jit" : "null", o[0], sum(o, 16));
  }
  { /* equation: out = (a * b) + x2(a) */
    const libxsmm_blasint e = libxsmm_meqn_create();
    const libxsmm_meqn_arg_shape s = libxsmm_create_meqn_arg_shape(4, 4, 4, LIBXSMM_DATATYPE_F32);
    const libxsmm_matrix_arg_attributes at = libxsmm_create_matrix_arg_attributes(
      LIBXSMM_MATRIX_ARG_TYPE_SINGULAR, LIBXSMM_MATRIX_ARG_SET_TYPE_NONE, 0, 0);
    libxsmm_meqn_function k;
    libxsmm_matrix_arg in[3];
    libxsmm_meqn_param p;
    libxsmm_meqn_push_back_binary_op(libxsmm_create_meqn_op_metadata(e, -1), LIBXSMM_MELTW_TYPE_BINARY_ADD, LIBXSMM_DATATYPE_F32, LIBXSMM_MELTW_FLAG_BINARY_NONE);
    libxsmm_meqn_push_back_binary_op(libxsmm_create_meqn_op_metadata(e, -1), LIBXSMM_MELTW_TYPE_BINARY_MUL, LIBXSMM_DATATYPE_F32, LIBXSMM_MELTW_FLAG_BINARY_NONE);
    libxsmm_meqn_push_back_arg(libxsmm_create_meqn_arg_metadata(e, 0), s, at);
    libxsmm_meqn_push_back_arg(libxsmm_create_meqn_arg_metadata(e, 1), s, at);
    libxsmm_meqn_push_back_unary_op(libxsmm_create_meqn_op_metadata(e, -1), LIBXSMM_MELTW_TYPE_UNARY_X2, LIBXSMM_DATATYPE_F32, LIBXSMM_MELTW_FLAG_UNARY_NONE);
    libxsmm_meqn_push_back_arg(libxsmm_create_meqn_arg_metadata(e, 2), s, at);
    k = libxsmm_dispatch_meqn(e, s);
    memset(in, 0, sizeof(in)); memset(&p, 0, sizeof(p)); memset(o, 0, sizeof(o));
    in[0].primary = a; in[1].primary = b; in[2].primary = a;
    if (k) { p.inputs = in; p.output.primary = o; k(&p); }
    printf("meqn %s %.1f %.1f\n", k ? "jit" : "null", o[0], sum(o, 16));
  }
  { /* an equation shape inference must reject: reduce without ROWS/COLS flag (upstream #905) */
    const libxsmm_blasint e = libxsmm_meqn_create();
    const libxsmm_meqn_arg_shape s = libxsmm_create_meqn_arg_shape(4, 4, 4, LIBXSMM_DATATYPE_F32);
    libxsmm_meqn_push_back_unary_op(libxsmm_create_meqn_op_metadata(e, -1), LIBXSMM_MELTW_TYPE_UNARY_REDUCE_X_OP_ADD, LIBXSMM_DATATYPE_F32, LIBXSMM_MELTW_FLAG_UNARY_NONE);
    libxsmm_meqn_push_back_arg(libxsmm_create_meqn_arg_metadata(e, 0), s,
      libxsmm_create_matrix_arg_attributes(LIBXSMM_MATRIX_ARG_TYPE_SINGULAR, LIBXSMM_MATRIX_ARG_SET_TYPE_NONE, 0, 0));
    printf("meqn_bad_reduce %s\n", libxsmm_dispatch_meqn(e, libxsmm_create_meqn_arg_shape(4, 1, 4, LIBXSMM_DATATYPE_F32)) ? "jit" : "null");
  }
  printf("stristr %d %d\n", libxsmm_stristr("in between of", "BeTwEEn") != NULL, libxsmm_stristr("ends with b", "Begins") != NULL);
  printf("strimatch %d\n", libxsmm_strimatch("Co Product A", "Corp Prod B", NULL));
  printf("hash %u\n", libxsmm_hash("libxsmm", 7, 25071975));
  return 0;
}
