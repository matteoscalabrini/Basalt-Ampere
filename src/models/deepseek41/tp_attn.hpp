// src/models/deepseek41/tp_attn.hpp - multi-GPU tensor-parallel dense attention (attn_q_b, attn_output_a, attn_output_b)
// across 2 or 4 P2P-capable Ampere GPUs with zero KV-cache replication.
//
// All cross-GPU transfers use posted P2P writes (never non-posted P2P BAR reads) with device-side monotonic sequence
// counters so both GPU 0's head graph and every peer's per-(layer, R) graph are 100% CUDA-graph capturable and
// replayable with zero host synchronization.
#pragma once

#include "basalt/model/multi_gpu.hpp"
#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/deepseek41/pack.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {
class LoadPlan;
}

namespace basalt::prefill::mmq {
class Context;
}

namespace basalt::models::deepseek41 {

struct DevTensor;

namespace tp_attn_kernels {

constexpr int kMaxTpPeers = 3;   // up to TP=4 (rank 0 + 3 peers)

struct PeerVoidPtrs {
    void* p[kMaxTpPeers] = {};
};
struct PeerU32Ptrs {
    uint32_t* p[kMaxTpPeers] = {};
};
struct PeerF32Ptrs {
    float* p[kMaxTpPeers] = {};
};
struct PeerI32Ptrs {
    int32_t* p[kMaxTpPeers] = {};
};

/// Single-block posted P2P broadcast of qr_q8_1 ([R][1280] Q8_1 = R * 1440 B) and qpos ([R] int32) to peers,
/// followed by system fence, device counter increment (*d_seq_qb), and release stores to peer d_go_qb words.
void push_qb_and_signal(const void* src_qr_q8, const int32_t* src_qpos, PeerVoidPtrs dst_qr_q8, PeerI32Ptrs dst_qpos,
                        PeerU32Ptrs dst_go_qb, int n_peers, int R, uint32_t* d_seq_qb, void* stream);

/// Spins on local VRAM *d_go until it reaches *d_seen + 1 (or *d_abort becomes non-zero), then advances *d_seen.
void wait_next_word(const uint32_t* d_go, uint32_t* d_seen, const uint32_t* d_abort, void* stream);

/// Copies [R][heads_per_rank * 512] floats from local src into [R][64 * 512] dst starting at head offset head0
/// using coalesced float4 stores (local on rank 0, posted P2P writes on peers).
void copy_q_local(const float* src_q_local, float* dst_q, int R, int heads_per_rank, int head0, void* stream);

/// Fused RoPE (last 64 dims of each 512-dim head) + coalesced float4 copy from local [R][heads_per_rank * 512]
/// into [R][64 * 512] dst at head offset head0 (local on rank 0, posted P2P writes on peers). Bitwise exact to
/// rope_rows + copy_q_local while saving one kernel launch and one full-tensor read/write per layer.
void rope_and_copy_q_local(const float* src_q_local, float* dst_q, const int32_t* pos, const RopeTable& rope,
                           int R, int heads_per_rank, int head0, void* stream);

/// Copies n_elems floats (multiple of 4, 16-byte aligned) using coalesced float4 stores (posted P2P writes on peers).
void copy_1d_f4(const float* src, float* dst, int64_t n_elems, void* stream);

/// System-scope fence followed by release store of *d_seen into *dst_done (on GPU 0 VRAM via posted P2P write).
void signal_seen(uint32_t* dst_done, const uint32_t* d_seen, void* stream);

/// Spins on local VRAM d_done[p] for every bit p set in peer_mask until each reaches *d_seq (or *d_abort != 0).
void wait_done_mask(const uint32_t* d_done, const uint32_t* d_seq, uint32_t peer_mask, const uint32_t* d_abort,
                    void* stream);

/// Splits [R][8 groups][4608 B] Q8_1 attention output on GPU 0: rank 0's G groups into local dst_rank0,
/// peer r's G groups into dst_peers[r-1] via coalesced posted uint4 P2P writes.
void scatter_attn_q8(const void* src_attn_q8, void* dst_rank0, PeerVoidPtrs dst_peers, int n_peers, int G, int R,
                     void* stream);

/// Increments *d_seq, flushes prior writes to system scope, and signals dst_go[0..n_peers-1] with release stores.
void inc_and_signal_peers(uint32_t* d_seq, PeerU32Ptrs dst_go, int n_peers, void* stream);

/// Rank-ordered FP32 sum: dst[i] = p0[i] + p1[i] (+ p2[i] + p3[i]) for n_elems floats (multiple of 4).
void reduce_sum_f32(const float* p0, const float* p1, const float* p2, const float* p3, int tp_n, float* dst,
                    int64_t n_elems, void* stream);

/// Prefill scatter: splits [n][8 groups][4096] FP32 attention output into rank 0 local + peer posted P2P buffers.
void scatter_attn_f32(const float* src_attn, float* dst_rank0, PeerF32Ptrs dst_peers, int n_peers, int G, int n,
                      void* stream);

}  // namespace tp_attn_kernels

class TpAttn {
public:
    static constexpr int kMaxTp = 4;
    static constexpr int kPrefillSub = 256;

    TpAttn();
    ~TpAttn();
    TpAttn(const TpAttn&) = delete;
    TpAttn& operator=(const TpAttn&) = delete;

    /// Returns desired TP degree (2 or 4) if all guards pass, or 1 if TP attention should remain disabled.
    static int want_tp(const model::GpuCards& gpus, const Pack& pack, int cut, std::vector<int>& devs_out);

    /// True for the 3 per-layer dense matrices sharded by TpAttn.
    static bool is_sharded_tensor(const std::string& name);

    /// Initializes TP attention for a full DsModel load: allocates shard 0 into `dev` (owned by DsModel) and
    /// shards 1..tp_n-1 on peer devices (owned by TpAttn), queues attn_q_b & attn_output_a reads in `plan`, and
    /// registers an `after_reads` step to column-shard attn_output_b from `embd_fd`.
    bool init(const Pack& pack, int embd_fd, const std::vector<int>& devs, int max_rows, core::LoadPlan& plan,
              std::map<std::string, DevTensor>& dev, std::string& err);

    /// Standalone initializer for parity/microbench tests using host MXFP8 weight buffers for `n_layers` layers.
    bool init_standalone(const std::vector<int>& devs, int n_layers, int max_rows,
                         const std::vector<const void*>& h_qb, const std::vector<const void*>& h_oa,
                         const std::vector<const void*>& h_ob, std::string& err);

    int tp_n() const { return tp_n_; }
    int n_layers() const { return n_layers_; }
    int max_rows() const { return max_rows_; }
    int device(int rank) const { return devs_[(size_t) rank]; }
    uint64_t freed_gpu0_bytes() const { return freed_gpu0_bytes_; }
    uint64_t peer_weight_bytes() const { return peer_weight_bytes_; }

    /// Captures (once per (il, R)) each peer's single-layer attention CUDA graph while all peers are idle, without launching.
    bool prepare_peers(int il, int R, float* d_q_dst_gpu0, const RopeTable& rope, std::string& err);
    /// Launches the already-prepared single-layer attention CUDA graphs on all peers (pure cudaGraphLaunch).
    bool launch_peers(int il, int R, std::string& err);
    /// Convenience wrapper: prepare_peers + launch_peers.
    /// Must NOT be called while GPU 0's stream is capturing; for graphed decode call right before cudaGraphLaunch.
    bool arm_peers(int il, int R, float* d_q_dst_gpu0, const RopeTable& rope, std::string& err);

    /// Captures (once per R) each peer's n_layers-deep persistent CUDA graph without launching it yet.
    bool prepare_window(int R, float* d_q_dst_gpu0, const RopeTable& rope0, const RopeTable& rope1,
                        const std::vector<int>& compress_ratio, std::string& err);
    /// Launches the already-prepared n_layers-deep persistent CUDA graphs on all peers (pure cudaGraphLaunch).
    bool launch_window(int R, std::string& err);
    /// Convenience wrapper: prepare_window + launch_window.
    bool arm_window(int R, float* d_q_dst_gpu0, const RopeTable& rope0, const RopeTable& rope1,
                    const std::vector<int>& compress_ratio, std::string& err);

    /// Enqueues rank 0's q_b + RoPE + peer push/join on GPU 0's stream (100% CUDA-graph capturable).
    void enqueue_qb_rank0(int il, int R, const void* d_qr_q8, const int32_t* d_qpos, const RopeTable& rope,
                          float* d_q_dst_gpu0, void* stream) const;

    /// Enqueues rank 0's wo_a + q8 + wo_b + peer scatter/join + rank-ordered FP32 sum on GPU 0's stream (graph-safe).
    void enqueue_out_rank0(int il, int R, const void* d_attn_q8, float* d_out_dst_gpu0, void* stream) const;

    /// Signals abort, synchronizes all peer streams, clears abort and resets device sequence counters.
    void abort_and_sync();

    /// Waits for all peer attention streams to drain (called before entering prefill).
    void sync_peers() const;

    /// Temporary prefill scratch (allocated during open_batch, freed during close_batch).
    bool open_prefill(std::string& err);
    void close_prefill();
    bool prefill_qb(int il, int S, const float* d_qr_gpu0, const int32_t* d_pos_gpu0, const RopeTable& rope,
                    float* d_q_gpu0, void* stream0, std::string& err);
    bool prefill_out(int il, int S, const float* d_attn_gpu0, float* d_out_gpu0, void* stream0, std::string& err);

private:
    struct RankCtrl0 {
        uint32_t seq_qb;
        uint32_t seq_out;
        uint32_t done_qb[tp_attn_kernels::kMaxTpPeers];
        uint32_t done_out[tp_attn_kernels::kMaxTpPeers];
    };
    struct PeerCtrl {
        uint32_t go_qb;
        uint32_t go_out;
        uint32_t seen_qb;
        uint32_t seen_out;
    };
    struct PeerGraphEntry {
        cudaGraphExec_t exec = nullptr;
        float* q_dst = nullptr;
        uint64_t last_used = 0;
    };
    static constexpr size_t kMaxSinglePeerRs = 2;   // cap single-layer peer_graphs_ to <=2 R values (~30 MiB/peer)
    static constexpr size_t kMaxWinPeerRs = 10;     // cap 40-layer peer_win_graphs_ to <=10 R values (~150 MiB/peer)
    uint64_t graph_tick_ = 0;
    std::vector<uint64_t> single_r_tick_;           // [R] last_used tick if any layer of peer_graphs_[*][*, R] is live
    void evict_single_r(int R);
    void evict_win_r(int R);
    struct PrefillIdxSlot {
        int32_t* wo_ids = nullptr; // [G * kPrefillSub]
        int32_t* bounds = nullptr; // [G + 3]
        int32_t* h_idx = nullptr;  // pinned host staging
        int n = -1;
    };
    struct PrefillRank {
        void* xq = nullptr;
        float* buf = nullptr;      // shared between q_local and attn_local (size kPrefillSub * H * 512)
        float* oa = nullptr;       // [kPrefillSub][G * 1024]
        float* out = nullptr;      // [kPrefillSub][5120]
        float* qr = nullptr;       // peer only: [kPrefillSub][1280]
        int32_t* pos = nullptr;    // peer only: [kPrefillSub]
        int32_t* ident = nullptr;  // [kPrefillSub]
        PrefillIdxSlot idx[2];     // 0: full kPrefillSub tile, 1: tail tile
        std::unique_ptr<prefill::mmq::Context> ctx;
    };

    bool init_common(const std::vector<int>& devs, int n_layers, int max_rows, std::string& err);
    const PrefillIdxSlot& select_prefill_idx(int rank, int n, cudaStream_t st);

    int tp_n_ = 0;
    int n_peers_ = 0;
    int n_layers_ = 0;
    int max_rows_ = 0;
    int heads_per_rank_ = 0;
    int groups_per_rank_ = 0;
    uint32_t peer_mask_ = 0;
    std::vector<int> devs_;
    uint64_t freed_gpu0_bytes_ = 0;
    uint64_t peer_weight_bytes_ = 0;

    // Sharded weight pointers [rank][layer]; rank 0 pointers are owned by DsModel::dev_ (or owned_rank0_ in standalone).
    std::array<std::vector<void*>, kMaxTp> qb_;
    std::array<std::vector<void*>, kMaxTp> oa_;
    std::array<std::vector<void*>, kMaxTp> ob_;
    std::vector<void*> owned_rank0_;
    std::array<std::vector<void*>, kMaxTp> peer_allocs_;

    // GPU 0 decode buffers & control block
    float* d_q_local0_ = nullptr;
    void* d_attn_q8_0_ = nullptr;
    float* d_oa_0_ = nullptr;
    void* d_oa_q8_0_ = nullptr;
    std::array<float*, kMaxTp> d_out_partial_ = {};
    RankCtrl0* d_ctrl0_ = nullptr;
    std::vector<void*> rank0_scratch_;

    // Peer decode streams, buffers, control blocks & per-(layer, R) graphs
    std::array<cudaStream_t, kMaxTp> peer_stream_ = {};
    std::array<cudaEvent_t, kMaxTp> peer_ev_done_ = {};
    cudaEvent_t ev_go_ = nullptr;
    std::array<void*, kMaxTp> peer_d_qr_q8_ = {};
    std::array<int32_t*, kMaxTp> peer_d_qpos_ = {};
    std::array<float*, kMaxTp> peer_d_q_local_ = {};
    std::array<void*, kMaxTp> peer_d_attn_q8_ = {};
    std::array<float*, kMaxTp> peer_d_oa_ = {};
    std::array<void*, kMaxTp> peer_d_oa_q8_ = {};
    std::array<float*, kMaxTp> peer_d_out_local_ = {};
    std::array<PeerCtrl*, kMaxTp> peer_d_ctrl_ = {};
    std::array<std::vector<PeerGraphEntry>, kMaxTp> peer_graphs_;
    std::array<std::vector<PeerGraphEntry>, kMaxTp> peer_win_graphs_;

    // Mapped pinned abort flag visible to all GPUs
    uint32_t* h_abort_ = nullptr;
    std::array<uint32_t*, kMaxTp> d_abort_ = {};

    // Temporary prefill state
    bool prefill_open_ = false;
    std::array<PrefillRank, kMaxTp> pf_;
    std::array<float*, kMaxTp> pf_out_partial_ = {};
};

}  // namespace basalt::models::deepseek41
