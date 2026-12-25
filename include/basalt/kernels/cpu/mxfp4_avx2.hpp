// include/basalt/kernels/cpu/mxfp4_avx2.hpp - AVX2 / AVX-VNNI multi-token dot products for MXFP4 expert rows against
// Q8_0 activations, bitwise equal per token to ggml's single-token AVX2 MXFP4 dot.
#pragma once

#include <cstddef>
#include <cstdint>

#include "basalt/kernels/cpu/swiglu.hpp"

namespace basalt::kernels::cpu {

/// Whether a layer's geometry fits column-major sparse W_down (rows multiple of 64, cols multiple of 32, <= 16384).
bool mxfp4_sparse_down_fits(int n_embd, int n_ff) noexcept;
/// Permutes a row-major MXFP4 W_down matrix [n_embd x n_ff] in place to column-major groups of 32 columns x 64-row chunks.
void mxfp4_permute_down_colmajor(uint8_t* down_blob, int n_embd, int n_ff);

#if defined(__x86_64__) || defined(_M_X64)

/// Whether a layer's geometry fits these kernels (rows a multiple of 64 values, at most 16384).
bool mxfp4_256_fits(int n_embd, int n_ff) noexcept;

/// ff[t][r] = swiglu(glu, gate_r . a[t], up_r . a[t]) for rows [r0, r1); gate rows at blob, up at blob + up_off.
void mxfp4_256_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1);

/// out[t][r] = w_r . a[t] for rows [r0, r1).
void mxfp4_256_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                         int r0, int r1);

/// Explicit ISA rungs (`_base`: AVX2 vpmaddubsw+vpmaddwd; `_vnni`: AVX-VNNI vpdpbusd behind cpu_avxvnni_ok).
void mxfp4_256_gu_rows_base(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                            const void* const* act, int nt, float* const* ff, int r0, int r1);
void mxfp4_256_gu_rows_vnni(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                            const void* const* act, int nt, float* const* ff, int r0, int r1);
void mxfp4_256_down_rows_base(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                              float* const* out, int r0, int r1);
void mxfp4_256_down_rows_vnni(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                              float* const* out, int r0, int r1);

/// Factored-bias, L1D K-tiled single-pass MXFP4 multi-token rows (bitwise invariant across nt=1..8 and row splits,
/// within ~1e-6 FP32 of ggml's two-accumulator dot; eliminates per-token 32B seed loads & strided double weight scans).
void mxfp4_256_gu_rows_fast(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                            const void* const* act, int nt, float* const* ff, int r0, int r1);
void mxfp4_256_down_rows_fast(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                              float* const* out, int r0, int r1);
void mxfp4_256_gu_rows_fast_base(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                                 const void* const* act, int nt, float* const* ff, int r0, int r1);
void mxfp4_256_gu_rows_fast_vnni(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                                 const void* const* act, int nt, float* const* ff, int r0, int r1);
void mxfp4_256_down_rows_fast_base(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                                   float* const* out, int r0, int r1);
void mxfp4_256_down_rows_fast_vnni(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                                   float* const* out, int r0, int r1);

/// Column-major sparse W_down in AVX2 + FMA: out[t][r] = sum_c w[r][c] * ff[t][c] in FP32 for rows [r0, r1)
/// (multiples of 64), reading only columns where some token's ff[t][c] != 0. Requires mxfp4_sparse_down_fits and cpu_avx2_ok().
void mxfp4_256_sparse_down_rows(const uint8_t* w_colmajor, int n_embd, int n_ff, const float* const* ff, int nt,
                                float* const* out, int r0, int r1);

#else

inline bool mxfp4_256_fits(int, int) noexcept { return false; }
inline void mxfp4_256_gu_rows(const uint8_t*, size_t, size_t, int, const SwiGlu&, const void* const*, int, float* const*,
                              int, int) {}
inline void mxfp4_256_down_rows(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}
inline void mxfp4_256_gu_rows_base(const uint8_t*, size_t, size_t, int, const SwiGlu&, const void* const*, int,
                                   float* const*, int, int) {}
inline void mxfp4_256_gu_rows_vnni(const uint8_t*, size_t, size_t, int, const SwiGlu&, const void* const*, int,
                                   float* const*, int, int) {}
inline void mxfp4_256_down_rows_base(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}
inline void mxfp4_256_down_rows_vnni(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}
inline void mxfp4_256_gu_rows_fast(const uint8_t*, size_t, size_t, int, const SwiGlu&, const void* const*, int,
                                   float* const*, int, int) {}
inline void mxfp4_256_down_rows_fast(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}
inline void mxfp4_256_gu_rows_fast_base(const uint8_t*, size_t, size_t, int, const SwiGlu&, const void* const*, int,
                                        float* const*, int, int) {}
inline void mxfp4_256_gu_rows_fast_vnni(const uint8_t*, size_t, size_t, int, const SwiGlu&, const void* const*, int,
                                        float* const*, int, int) {}
inline void mxfp4_256_down_rows_fast_base(const uint8_t*, size_t, int, const void* const*, int, float* const*, int,
                                          int) {}
inline void mxfp4_256_down_rows_fast_vnni(const uint8_t*, size_t, int, const void* const*, int, float* const*, int,
                                          int) {}
inline void mxfp4_256_sparse_down_rows(const uint8_t*, int, int, const float* const*, int, float* const*, int, int) {}

#endif

}  // namespace basalt::kernels::cpu
