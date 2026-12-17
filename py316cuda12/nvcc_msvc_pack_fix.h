// nvcc_msvc_pack_fix.h  --  "Fix A": c10::complex stays EXACTLY as it is (class-level alignas, same symbols, same layout).
//
//   nvcc ... --pre-include C:/full/path/nvcc_msvc_pack_fix.h ...        (nvcc translation units only)
//   CMake: string(APPEND CMAKE_CUDA_FLAGS " --pre-include \"${CMAKE_SOURCE_DIR}/cmake/nvcc_msvc_pack_fix.h\"")
//
// Why it should work: NVIDIA says the 12.9 bug is cudafe++ mis-reconciling an alignas(16) class with the
// `#pragma pack(push, _CRT_PACKING)` (= 8) that every MSVC STL header opens (std::optional's storage).
// If the STL packs at 16 there is nothing to reconcile (alignas(16) <= pack 16).  MSVC layouts do not change:
// explicitly aligned types ignore #pragma pack and no STL type has a natural alignment above 8.
// The static_assert lock (PASTE #2/#3 in complex_paste_blocks.h) turns any remaining disagreement into a compile error.
//
// -D_CRT_PACKING=16 on the command line does NOT work (vadefs.h defines it unconditionally and wins),
// hence: include the first CRT header, then redefine.
#pragma once

#if defined(_MSC_VER) && defined(__CUDACC__) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ == 12) && (__CUDACC_VER_MINOR__ >= 9)
#include <crtdefs.h> // first CRT header; this is where _CRT_PACKING gets defined (as 8)
#undef _CRT_PACKING
#define _CRT_PACKING 16
#define NVCC_MSVC_PACK_FIX_ACTIVE 1
#define NVCC_MSVC_PACK_STR2(x) #x
#define NVCC_MSVC_PACK_STR(x) NVCC_MSVC_PACK_STR2(x)
// #pragma message("nvcc_msvc_pack_fix.h active: _CRT_PACKING=" NVCC_MSVC_PACK_STR(_CRT_PACKING))
#endif
