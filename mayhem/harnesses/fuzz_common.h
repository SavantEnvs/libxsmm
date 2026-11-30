/* Shared byte reader for the libxsmm fuzz harnesses (mayhem layer). */
#ifndef LIBXSMM_FUZZ_COMMON_H
#define LIBXSMM_FUZZ_COMMON_H
#include <libxsmm.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct fz { const uint8_t* p; size_t n; } fz;

static uint8_t fz_u8(fz* f) {
  if (f->n == 0) return 0;
  f->n--; return *f->p++;
}
static uint16_t fz_u16(fz* f) { uint16_t lo = fz_u8(f); return (uint16_t)(lo | (fz_u8(f) << 8)); }
static uint32_t fz_u32(fz* f) { uint32_t lo = fz_u16(f); return lo | ((uint32_t)fz_u16(f) << 16); }

/* The datatypes the samples/ and tests/ drive TPPs, equations and GEMMs with. */
static const libxsmm_datatype fz_types[] = {
  LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_F16, LIBXSMM_DATATYPE_F64,
  LIBXSMM_DATATYPE_BF8, LIBXSMM_DATATYPE_HF8, LIBXSMM_DATATYPE_I8, LIBXSMM_DATATYPE_U8,
  LIBXSMM_DATATYPE_I16, LIBXSMM_DATATYPE_I32, LIBXSMM_DATATYPE_I64, LIBXSMM_DATATYPE_IMPLICIT
};
static libxsmm_datatype fz_type(fz* f) {
  return fz_types[fz_u8(f) % (sizeof(fz_types) / sizeof(fz_types[0]))];
}
/* a concrete element type (no IMPLICIT): for operands that hold data, e.g. GEMM A and B */
static libxsmm_datatype fz_in_type(fz* f) {
  return fz_types[fz_u8(f) % (sizeof(fz_types) / sizeof(fz_types[0]) - 1)];
}
/* GEMM flag bits that change data layout/semantics only. The remaining bits select the kernel's
 * call ABI (USE_XGEMM_EXT_ABI -> libxsmm_gemm_ext_param, BATCH_REDUCE_* -> pointer/offset arrays and a
 * count in op.tertiary, tile-config bits for AMX), which the harness defines itself. */
#define FZ_GEMM_FLAG_MASK (LIBXSMM_GEMM_FLAG_TRANS_A | LIBXSMM_GEMM_FLAG_TRANS_B | LIBXSMM_GEMM_FLAG_BETA_0 | \
  LIBXSMM_GEMM_FLAG_ALIGN_A | LIBXSMM_GEMM_FLAG_ALIGN_C_NTS_HINT | LIBXSMM_GEMM_FLAG_VNNI_A | \
  LIBXSMM_GEMM_FLAG_VNNI_B | LIBXSMM_GEMM_FLAG_VNNI_C)
#endif
