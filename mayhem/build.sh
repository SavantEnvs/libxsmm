#!/usr/bin/env bash
#
# mayhem/build.sh — build libxsmm's fuzz targets and the functional oracle.
#
# Three builds of the static library with upstream's own Makefile (separate object/lib dirs):
#   lib/libxsmm.a                    normal flags -> mayhem/build/selftest + upstream tests (oracle)
#   mayhem/build/lib-fuzz/libxsmm.a  clang, ASan+UBSan+SanCov, DWARF 3 -> libFuzzer target (memutil)
#   mayhem/build/lib-afl/libxsmm.a   afl-clang-fast, ASan+UBSan, DWARF 3 -> AFL file-input targets
#                                    (meqn, meltw, gemm, fsspmdm, packed: one process per input)
# UBSan's `alignment` check is relaxed: libxsmm_hash's CRC32 path reads unaligned 32/64-bit words by
# design (src/libxsmm_hash.c), which fires on every unaligned input. ASan and the rest of UBSan halt.
set -euo pipefail
[ -n "${SOURCE_DATE_EPOCH:-}" ] || unset SOURCE_DATE_EPOCH

: "${SANITIZER_FLAGS=-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer}"
: "${DEBUG_FLAGS:=-g -gdwarf-3}"
: "${CC:=clang}" ; : "${CXX:=clang++}" ; : "${LIB_FUZZING_ENGINE:=-fsanitize=fuzzer}"
: "${MAYHEM_JOBS:=$(nproc)}"
: "${COVERAGE_FLAGS=}"
: "${STANDALONE_FUZZ_MAIN:=/opt/mayhem/StandaloneFuzzTargetMain.c}"
export SANITIZER_FLAGS DEBUG_FLAGS CC CXX LIB_FUZZING_ENGINE MAYHEM_JOBS COVERAGE_FLAGS

SRC="${SRC:-/mayhem}"
cd "$SRC"
B="$SRC/mayhem/build"
mkdir -p "$B"
MK=(make -j"$MAYHEM_JOBS" STATIC=1 BLAS=0 FC= lib)
LIBS=(-lm -lpthread -ldl -lrt)
SAN="$SANITIZER_FLAGS"
[ -z "$SAN" ] || SAN="$SAN -fno-sanitize=alignment"

# 1) Oracle build: the library with upstream's normal flags (+ optional coverage).
"${MK[@]}" CC="$CC" CXX="$CXX" ECFLAGS="$COVERAGE_FLAGS" ELDFLAGS="$COVERAGE_FLAGS"
"$CC" -O2 $COVERAGE_FLAGS -Iinclude mayhem/selftest.c lib/libxsmm.a "${LIBS[@]}" -o "$B/selftest"
# upstream's own unit tests (the header-only ones compile the library sources themselves)
for t in hash memory math registry matdiff malloc; do
  lib=lib/libxsmm.a; grep -q libxsmm_source.h "tests/$t.c" && lib=
  "$CC" -O2 $COVERAGE_FLAGS -DLIBXSMM_NOFORTRAN -Iinclude "tests/$t.c" $lib "${LIBS[@]}" -o "$B/test_$t"
done

# 2) libFuzzer build: instrument the library itself (sanitizers + SanCov + DWARF 3).
"${MK[@]}" CC="$CC" CXX="$CXX" BLDDIR="$B/obj-fuzz" OUTDIR="$B/lib-fuzz" \
  ECFLAGS="$SAN -fsanitize=fuzzer-no-link $DEBUG_FLAGS" ELDFLAGS="$SAN"
"$CXX" $SAN $DEBUG_FLAGS -c mayhem/lsan_off.cc -o "$B/lsan_off.o"
"$CC" $SAN $DEBUG_FLAGS -c "$STANDALONE_FUZZ_MAIN" -o "$B/standalone_main.o"
for h in memutil; do
  "$CXX" $SAN $DEBUG_FLAGS $LIB_FUZZING_ENGINE -Iinclude -x c "mayhem/harnesses/${h}_fuzzer.c" -x none \
    "$B/lib-fuzz/libxsmm.a" "$B/lsan_off.o" "${LIBS[@]}" -o "$SRC/${h}_fuzzer"
  "$CXX" $SAN $DEBUG_FLAGS -Iinclude -x c "mayhem/harnesses/${h}_fuzzer.c" -x none \
    "$B/standalone_main.o" "$B/lib-fuzz/libxsmm.a" "$B/lsan_off.o" "${LIBS[@]}" -o "$SRC/${h}_fuzzer-standalone"
done

# 3) AFL build for the JIT targets: mayhem/harnesses/afl_main.c runs one input per process.
"${MK[@]}" CC=afl-clang-fast CXX=afl-clang-fast++ BLDDIR="$B/obj-afl" OUTDIR="$B/lib-afl" \
  ECFLAGS="$SAN $DEBUG_FLAGS" ELDFLAGS="$SAN"
afl-clang-fast++ $SAN $DEBUG_FLAGS -c mayhem/lsan_off.cc -o "$B/lsan_off_afl.o"
afl-clang-fast $SAN $DEBUG_FLAGS -c mayhem/harnesses/afl_main.c -o "$B/afl_main.o"
for h in meqn meltw gemm fsspmdm packed; do
  afl-clang-fast++ $SAN $DEBUG_FLAGS -Iinclude -x c "mayhem/harnesses/${h}_fuzzer.c" -x none \
    "$B/afl_main.o" "$B/lib-afl/libxsmm.a" "$B/lsan_off_afl.o" "${LIBS[@]}" -o "$SRC/${h}_fuzzer"
done
echo "build.sh: done"
