/*
 * Run-once file-input driver for the AFL targets (meqn, meltw, gemm, fsspmdm, packed): reads the file named by
 * argv[1] and hands it to libxsmm_fuzz_one() once. AFL's fork server gives every input a fresh
 * process, which these targets need (equations cannot be freed; the reference path exit()s).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int libxsmm_fuzz_one(const uint8_t* data, size_t size);
__attribute__((weak)) int libxsmm_fuzz_init(int* argc, char*** argv);

int main(int argc, char** argv) {
  FILE* f;
  uint8_t* buf;
  long n;
  if (argc < 2) { fprintf(stderr, "usage: %s <input file>\n", argv[0]); return 2; }
  if (libxsmm_fuzz_init) libxsmm_fuzz_init(&argc, &argv);
  f = fopen(argv[1], "rb");
  if (f == NULL) { perror(argv[1]); return 2; }
  fseek(f, 0, SEEK_END); n = ftell(f); fseek(f, 0, SEEK_SET);
  if (n < 0) n = 0;
  buf = (uint8_t*)malloc((size_t)n + 1);
  if (n > 0 && fread(buf, 1, (size_t)n, f) != (size_t)n) { perror("fread"); return 2; }
  fclose(f);
  libxsmm_fuzz_one(buf, (size_t)n);
  free(buf);
  return 0;
}
