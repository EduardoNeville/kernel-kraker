#pragma once

// Measurement-only selector for the sm_61 single-column mmvq geometry (mmvq.cu). The P40 cannot
// lock clocks and its per-invocation variance is 25-46% (docs/CALIBRATION.md), so a 5-10% kernel
// change is only visible if both variants are timed microseconds apart in one process.
//
// KRAKER_MMVQ_GEOM  0 (default) shipping geometry. An unset variable must never hand a user a
//                               different kernel, so 0 is bit-identical to the code without this
//                               file and any value outside 0..2 also falls back to 0.
//                   1           q2_K/q3_K: two warps instead of four when there are few rows, so
//                               the warps that start past the end of the K row do not exist.
//                   2           on top of 1: four rows at few rows for the 32-value types (q8_0
//                               and friends, which ignore that flag today) and eight rows for
//                               q4_K/q5_K on the short-K path.
//
// The geometry is baked into each kernel's __launch_bounds__, shared arrays and accumulator count,
// so it cannot become a runtime value inside the kernel -- the cached value below only decides
// which instantiation the host launches.
//
// Nothing ships with a non-zero value: the knob has exactly one caller, `p40-matvec --ab`.
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 610

#include <stdlib.h>

static int kraker_mmvq_geom_value = -1; // -1: not read yet

// Re-reads KRAKER_MMVQ_GEOM. Exists for measurement only. Defined here rather than inline so the
// harness can link against it from the shared libraries.
extern "C" void kraker_mmvq_geom_reload(void) {
    const char * e = getenv("KRAKER_MMVQ_GEOM");
    const int    v = e ? atoi(e) : 0;
    kraker_mmvq_geom_value = (v < 0 || v > 2) ? 0 : v;
}

static inline int kraker_mmvq_geom(void) {
    if (kraker_mmvq_geom_value < 0) {
        kraker_mmvq_geom_reload();
    }
    return kraker_mmvq_geom_value;
}

#endif
