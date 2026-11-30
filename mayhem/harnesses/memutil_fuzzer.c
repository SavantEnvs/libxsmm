/*
 * Fuzz libxsmm's string/memory utilities and the user-data code registry:
 * libxsmm_stristr/stristrn/strimatch, libxsmm_hash/hash_string, libxsmm_diff/memcmp
 * (libxsmm_memory.c, libxsmm_hash.c) and libxsmm_xregister/xdispatch/xrelease (libxsmm_main.c).
 * Every key registered by an input is released before returning, so the registry is the same
 * for every input.
 */
#include "fuzz_common.h"
#include <stdlib.h>

int LLVMFuzzerInitialize(int* argc, char*** argv) {
  (void)argc; (void)argv;
  libxsmm_init();
  return 0;
}

int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  fz f = { data, size };
  const uint8_t cut = fz_u8(&f), dl = fz_u8(&f);
  const unsigned int seed = fz_u32(&f);
  size_t la, lb, ld;
  char *a, *b, *d;
  volatile unsigned long long sink = 0;
  if (size < 8) return -1;
  /* split the rest into three NUL-terminated strings: a, b, delimiters */
  la = f.n ? (size_t)cut % (f.n + 1) : 0;
  lb = f.n - la;
  ld = (size_t)dl % 4; if (ld > lb) ld = lb;
  lb -= ld;
  a = (char*)malloc(la + 1); b = (char*)malloc(lb + 1); d = (char*)malloc(ld + 1);
  memcpy(a, f.p, la); a[la] = 0;
  memcpy(b, f.p + la, lb); b[lb] = 0;
  memcpy(d, f.p + la + lb, ld); d[ld] = 0;

  sink += (unsigned long long)(size_t)libxsmm_stristr(a, b);
  sink += (unsigned long long)(size_t)libxsmm_stristrn(a, b, (size_t)(seed & 0x3f));
  sink += (unsigned long long)libxsmm_strimatch(a, b, ld ? d : NULL);
  sink += libxsmm_hash_string(a);
  sink += libxsmm_hash(f.p, (unsigned int)f.n, seed);
  {
    const size_t n = LIBXSMM_MIN(la, lb);
    sink += (unsigned long long)libxsmm_memcmp(a, b, n);
    if (n <= 255) sink += libxsmm_diff(a, b, (unsigned char)n);
  }
  /* registry: register b's bytes under key a (keys are bounded by LIBXSMM_DESCRIPTOR_MAXSIZE) */
  if (la > 0) {
    void* v = libxsmm_xregister(a, la, lb + 1, b);
    if (v != NULL) {
      const void* w = libxsmm_xdispatch(a, la);
      if (w != v || memcmp(w, b, lb + 1) != 0) abort(); /* dispatched value must equal registered */
      libxsmm_xrelease(a, la);
    }
  }
  (void)sink;
  free(a); free(b); free(d);
  return 0;
}
