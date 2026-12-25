// src/models/deepseek41/tp_attn.cu - posted P2P write, doorbell sync, scatter, and rank-ordered FP32 reduction
// kernels for DeepSeek-V4.1 tensor-parallel dense attention.
#include "models/deepseek41/tp_attn.hpp"

#include "basalt/kernels/doorbell.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::deepseek41::tp_attn_kernels {
namespace {

constexpr int kQrVecsPerRow = (kAttnQRank / 32) * 36 / 16;      // 1440 / 16 = 90 uint4
constexpr int kAttnQ8GroupVecs = (kAttnGroupIn / 32) * 36 / 16; // 4608 / 16 = 288 uint4
constexpr int kFullQStrideF4 = (kAttnHeads * kAttnHeadDim) / 4; // 32768 / 4 = 8192 float4

__global__ void __launch_bounds__(256)
push_qb_and_signal_kernel(const uint4* __restrict__ src_qr, const int32_t* __restrict__ src_qpos,
                          PeerVoidPtrs dst_qr, PeerI32Ptrs dst_qpos, PeerU32Ptrs dst_go,
                          int n_peers, int R, uint32_t* d_seq_qb) {
    const int n_vecs = R * kQrVecsPerRow;
    for (int i = (int) threadIdx.x; i < n_vecs; i += (int) blockDim.x) {
        const uint4 v = src_qr[i];
#pragma unroll
        for (int p = 0; p < kMaxTpPeers; ++p) {
            if (p < n_peers) static_cast<uint4*>(dst_qr.p[p])[i] = v;
        }
    }
    for (int i = (int) threadIdx.x; i < R; i += (int) blockDim.x) {
        const int32_t pos = src_qpos[i];
#pragma unroll
        for (int p = 0; p < kMaxTpPeers; ++p) {
            if (p < n_peers) dst_qpos.p[p][i] = pos;
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t seq = *d_seq_qb + 1u;
        *d_seq_qb = seq;
#pragma unroll
        for (int p = 0; p < kMaxTpPeers; ++p) {
            if (p < n_peers) kernels::doorbell_store_release(dst_go.p[p], seq);
        }
    }
}

__global__ void wait_next_word_kernel(const uint32_t* d_go, uint32_t* d_seen, const uint32_t* d_abort) {
    const uint32_t want = *d_seen + 1u;
    if (kernels::doorbell_spin(d_go, want, d_abort, 64)) {
        *d_seen = want;
    }
}

__global__ void __launch_bounds__(256)
copy_q_local_kernel(const float4* __restrict__ src, float4* __restrict__ dst, int total_f4, int cols4, int col0_4) {
    const int stride = (int) gridDim.x * (int) blockDim.x;
    for (int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x; i < total_f4; i += stride) {
        const int t = i / cols4;
        const int c4 = i - t * cols4;
        dst[t * kFullQStrideF4 + col0_4 + c4] = src[i];
    }
}

__device__ __forceinline__ void rotate_pair_tp(float& x0, float& x1, float pos, float step, float mscale, bool inverse) {
    float s, c;
    sincosf(pos * step, &s, &c);
    c *= mscale;
    s *= mscale;
    if (inverse) s = -s;
    const float a = x0 * c - x1 * s;
    const float b = x0 * s + x1 * c;
    x0 = a;
    x1 = b;
}

// One 128-thread block per (token, local head): 128 float4s = 512 floats = one full head.
// Threads 0..111 copy dims 0..447 untouched; threads 112..127 rotate dims 448..511 (32 interleaved pairs)
// with the exact same arithmetic as rope_rows_kernel, then write coalesced float4s directly to GPU 0.
__global__ void __launch_bounds__(128)
rope_and_copy_q_local_kernel(const float4* __restrict__ src, float4* __restrict__ dst, const int32_t* __restrict__ pos,
                             RopeTable rope, int heads_per_rank, int head0, bool inverse) {
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int t = row / heads_per_rank;
    const int h = row - t * heads_per_rank;
    float4 v = src[row * 128 + tid];
    if (tid >= 112) {
        const float pf = (float) pos[t];
        const int p0 = (tid - 112) * 2;
        rotate_pair_tp(v.x, v.y, pf, rope.step[p0], rope.mscale, inverse);
        rotate_pair_tp(v.z, v.w, pf, rope.step[p0 + 1], rope.mscale, inverse);
    }
    dst[(t * kAttnHeads + head0 + h) * 128 + tid] = v;
}

__global__ void __launch_bounds__(256)
copy_1d_f4_kernel(const float4* __restrict__ src, float4* __restrict__ dst, int64_t n4) {
    const int64_t stride = (int64_t) gridDim.x * (int64_t) blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x; i < n4; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void signal_seen_kernel(uint32_t* dst_done, const uint32_t* d_seen) {
    __threadfence_system();
    kernels::doorbell_store_release(dst_done, *d_seen);
}

__global__ void wait_done_mask_kernel(const uint32_t* d_done, const uint32_t* d_seq, uint32_t peer_mask,
                                      const uint32_t* d_abort) {
    const uint32_t want = *d_seq;
#pragma unroll
    for (int p = 0; p < kMaxTpPeers; ++p) {
        if (peer_mask & (1u << p)) {
            if (!kernels::doorbell_spin(d_done + p, want, d_abort, 64)) return;
        }
    }
}

__global__ void __launch_bounds__(256)
scatter_attn_q8_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst0, PeerVoidPtrs dst_peers,
                       int G, int total_vecs) {
    const int stride = (int) gridDim.x * (int) blockDim.x;
    for (int idx = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x; idx < total_vecs; idx += stride) {
        const int tg = idx / kAttnQ8GroupVecs;
        const int v = idx - tg * kAttnQ8GroupVecs;
        const int t = tg >> 3;
        const int g = tg & 7;
        const int rank = g / G;
        const int gloc = g - rank * G;
        const int dst_idx = (t * G + gloc) * kAttnQ8GroupVecs + v;
        const uint4 val = src[idx];
        if (rank == 0) {
            dst0[dst_idx] = val;
        } else {
            static_cast<uint4*>(dst_peers.p[rank - 1])[dst_idx] = val;
        }
    }
}

__global__ void inc_and_signal_peers_kernel(uint32_t* d_seq, PeerU32Ptrs dst_go, int n_peers) {
    const uint32_t seq = *d_seq + 1u;
    *d_seq = seq;
    __threadfence_system();
#pragma unroll
    for (int p = 0; p < kMaxTpPeers; ++p) {
        if (p < n_peers) kernels::doorbell_store_release(dst_go.p[p], seq);
    }
}

__global__ void __launch_bounds__(256)
reduce_sum_f32_2_kernel(const float4* __restrict__ p0, const float4* __restrict__ p1,
                        float4* __restrict__ dst, int64_t n4) {
    const int64_t stride = (int64_t) gridDim.x * (int64_t) blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x; i < n4; i += stride) {
        const float4 a = p0[i];
        const float4 b = p1[i];
        dst[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}

__global__ void __launch_bounds__(256)
reduce_sum_f32_4_kernel(const float4* __restrict__ p0, const float4* __restrict__ p1,
                        const float4* __restrict__ p2, const float4* __restrict__ p3,
                        float4* __restrict__ dst, int64_t n4) {
    const int64_t stride = (int64_t) gridDim.x * (int64_t) blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x; i < n4; i += stride) {
        const float4 a = p0[i];
        const float4 b = p1[i];
        const float4 c = p2[i];
        const float4 d = p3[i];
        dst[i] = make_float4(((a.x + b.x) + c.x) + d.x,
                             ((a.y + b.y) + c.y) + d.y,
                             ((a.z + b.z) + c.z) + d.z,
                             ((a.w + b.w) + c.w) + d.w);
    }
}

__global__ void __launch_bounds__(256)
copy_u4_p2p_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, int64_t n_vecs) {
    const int64_t stride = (int64_t) gridDim.x * (int64_t) blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * (int64_t) blockDim.x + (int64_t) threadIdx.x; i < n_vecs; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void __launch_bounds__(128)
scatter_ob_shard_u4_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst,
                           int n_rows, int shard_vecs, int full_row_vecs, int col_off_vecs) {
    for (int row = (int) blockIdx.x; row < n_rows; row += (int) gridDim.x) {
        const uint4* s = src + (size_t) row * (size_t) shard_vecs;
        uint4* d = dst + (size_t) row * (size_t) full_row_vecs + col_off_vecs;
        for (int c = (int) threadIdx.x; c < shard_vecs; c += (int) blockDim.x) {
            d[c] = s[c];
        }
    }
}

}  // namespace

void push_qb_and_signal(const void* src_qr_q8, const int32_t* src_qpos, PeerVoidPtrs dst_qr_q8, PeerI32Ptrs dst_qpos,
                        PeerU32Ptrs dst_go_qb, int n_peers, int R, uint32_t* d_seq_qb, void* stream) {
    push_qb_and_signal_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint4*>(src_qr_q8), src_qpos, dst_qr_q8, dst_qpos, dst_go_qb, n_peers, R, d_seq_qb);
}

void wait_next_word(const uint32_t* d_go, uint32_t* d_seen, const uint32_t* d_abort, void* stream) {
    wait_next_word_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(d_go, d_seen, d_abort);
}

void copy_q_local(const float* src_q_local, float* dst_q, int R, int heads_per_rank, int head0, void* stream) {
    const int cols4 = heads_per_rank * (kAttnHeadDim / 4);
    const int total_f4 = R * cols4;
    int blocks = (total_f4 + 255) / 256;
    if (blocks > 128) blocks = 128;
    if (blocks < 1) blocks = 1;
    copy_q_local_kernel<<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const float4*>(src_q_local), reinterpret_cast<float4*>(dst_q), total_f4, cols4,
        head0 * (kAttnHeadDim / 4));
}

void rope_and_copy_q_local(const float* src_q_local, float* dst_q, const int32_t* pos, const RopeTable& rope,
                           int R, int heads_per_rank, int head0, void* stream) {
    const int n_rows = R * heads_per_rank;
    if (n_rows <= 0) return;
    rope_and_copy_q_local_kernel<<<(unsigned) n_rows, 128, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const float4*>(src_q_local), reinterpret_cast<float4*>(dst_q), pos, rope,
        heads_per_rank, head0, false);
}

void copy_1d_f4(const float* src, float* dst, int64_t n_elems, void* stream) {
    const int64_t n4 = n_elems / 4;
    if (n4 <= 0) return;
    int64_t blocks = (n4 + 255) / 256;
    if (blocks > 128) blocks = 128;
    if (blocks < 1) blocks = 1;
    copy_1d_f4_kernel<<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const float4*>(src), reinterpret_cast<float4*>(dst), n4);
}

void signal_seen(uint32_t* dst_done, const uint32_t* d_seen, void* stream) {
    signal_seen_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(dst_done, d_seen);
}

void wait_done_mask(const uint32_t* d_done, const uint32_t* d_seq, uint32_t peer_mask, const uint32_t* d_abort,
                    void* stream) {
    if (peer_mask == 0u) return;
    wait_done_mask_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(d_done, d_seq, peer_mask, d_abort);
}

void scatter_attn_q8(const void* src_attn_q8, void* dst_rank0, PeerVoidPtrs dst_peers, int n_peers, int G, int R,
                     void* stream) {
    (void) n_peers;
    const int total_vecs = R * kAttnGroups * kAttnQ8GroupVecs;
    int blocks = (total_vecs + 255) / 256;
    if (blocks > 128) blocks = 128;
    if (blocks < 1) blocks = 1;
    scatter_attn_q8_kernel<<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint4*>(src_attn_q8), static_cast<uint4*>(dst_rank0), dst_peers, G, total_vecs);
}

void inc_and_signal_peers(uint32_t* d_seq, PeerU32Ptrs dst_go, int n_peers, void* stream) {
    inc_and_signal_peers_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(d_seq, dst_go, n_peers);
}

void reduce_sum_f32(const float* p0, const float* p1, const float* p2, const float* p3, int tp_n, float* dst,
                    int64_t n_elems, void* stream) {
    const int64_t n4 = n_elems / 4;
    if (n4 <= 0) return;
    int64_t blocks = (n4 + 255) / 256;
    if (blocks > 128) blocks = 128;
    if (blocks < 1) blocks = 1;
    if (tp_n == 2) {
        reduce_sum_f32_2_kernel<<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>(
            reinterpret_cast<const float4*>(p0), reinterpret_cast<const float4*>(p1),
            reinterpret_cast<float4*>(dst), n4);
    } else {
        reduce_sum_f32_4_kernel<<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>(
            reinterpret_cast<const float4*>(p0), reinterpret_cast<const float4*>(p1),
            reinterpret_cast<const float4*>(p2), reinterpret_cast<const float4*>(p3),
            reinterpret_cast<float4*>(dst), n4);
    }
}

void copy_u4_p2p(const void* src, void* dst, int64_t n_vecs, void* stream) {
    if (n_vecs <= 0) return;
    int64_t blocks = (n_vecs + 255) / 256;
    if (blocks > 256) blocks = 256;
    if (blocks < 1) blocks = 1;
    copy_u4_p2p_kernel<<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint4*>(src), static_cast<uint4*>(dst), n_vecs);
}

void scatter_ob_shard_u4(const void* src, void* dst, int n_rows, int shard_vecs, int full_row_vecs,
                         int col_off_vecs, void* stream) {
    if (n_rows <= 0 || shard_vecs <= 0) return;
    int blocks = n_rows;
    if (blocks > 512) blocks = 512;
    scatter_ob_shard_u4_kernel<<<(unsigned) blocks, 128, 0, (cudaStream_t) stream>>>(
        static_cast<const uint4*>(src), static_cast<uint4*>(dst), n_rows, shard_vecs, full_row_vecs, col_off_vecs);
}

}  // namespace basalt::models::deepseek41::tp_attn_kernels
