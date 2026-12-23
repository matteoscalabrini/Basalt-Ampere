// src/models/deepseek41/prefill_ffn_internal.hpp - PrefillFfnImpl, the routed and shared experts over a chunk of prompt tokens. With gpu-mode
// split one instance runs one card's layers: its buffers live on that device and it stages experts from that card's tier.
//
// Routed: a chunk groups (token, slot) pairs by expert. The MMQ products (gate/up, clamped SwiGLU, down) run on all
// the expert's rows together. The first two groups can take weights copied from pinned RAM during attention. Staging
// of later launches overlaps the products of the previous one. A second card computes its own
// experts and a share of the RAM ones, read over its own link, beside the main card (prefill::PeerShare); in a short chunk
// the CPU also takes RAM experts with few rows. Their rows join the main card's before the weighted sum. Shared: the dense
// matvec over columns of up to eight tokens.
#pragma once

#include "basalt/core/device_copy.hpp"
#include "basalt/log.hpp"
#include "models/deepseek41/prefill_ffn.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/prefill_plan.hpp"
#include "models/deepseek41/stq_peer_prefill.hpp"
#include "basalt/core/expert_tier.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace basalt::models::deepseek41 {

namespace prefill_ffn_detail {

using prefillp::kStageExperts;
constexpr int kReadThreads = 8;     // concurrent blob reads
constexpr int kSharedRows = 1024;   // tokens per shared-expert sub-chunk
constexpr int kCpuRows = 8;         // a RAM expert with this few rows in a short chunk may stay on the CPU
constexpr int kNvfp4 = 40;          // ggml's NVFP4: its blob ends in the FP32 scale tail
constexpr int kStqChunkRows = 2048; // row sub-chunk for STQ/EXL3 FP16 GEMM (fits inside xq1_/xq2_/gu_)
constexpr int kStqFusedRows = 24;   // experts with <= this many rows run fused exl3_expert_grouped (avoids 70 MiB FP16 materialization)

struct CpuRows {
    std::vector<kernels::cpu::ExpertJobMulti> jobs;
    std::vector<int32_t> act_tokens, pair;   // distinct input tokens, then one (token, slot) pair per output

    void add(const Geometry& g, const PromptHost& host, const uint8_t* blob, const std::vector<int32_t>& pairs,
             std::vector<int32_t>& tok_row);
    void run(const PromptHost& host, const kernels::cpu::NativeFmt& fmt, kernels::cpu::ExpertPool& pool);
};

struct alignas(32) StqFusedPlan {
    unsigned long long ptr;
    int32_t start[2];
    int32_t ng;
};

// Both products must stay inside the blob to use per-expert pointers without staging padding.
inline bool direct_weights(const ExpertLayer& layer, const Geometry& g) {
    namespace mmq = basalt::prefill::mmq;
    return mmq::read_past_bytes(layer.gu_type, g.n_embd) == 0 && mmq::read_past_bytes(layer.d_type, g.n_ff_exp) == 0;
}

// The scale tails of a launch's experts (NVFP4 only), either via per-expert device pointers or strided staging blobs.
inline basalt::prefill::mmq::ClampedTails clamped_tails_of(const ExpertLayer& el, const void* const* w_ptrs,
                                                    const uint8_t* blobs, const int32_t* bounds, int n) {
    basalt::prefill::mmq::ClampedTails t;
    if (el.gu_type != kNvfp4) return t;
    t.ptrs = reinterpret_cast<const uint8_t* const*>(w_ptrs);
    t.blobs = blobs;
    t.stride = staged_stride(el);
    t.tail_off = el.blob_bytes - kernels::cpu::kNvfp4Tail;
    t.bounds = bounds;
    t.n = n;
    return t;
}

inline ExpertTails tails_of(const ExpertLayer& el, const uint8_t* blobs, const int32_t* bounds, int n) {
    ExpertTails t;
    if (el.gu_type != kNvfp4) return t;
    t.blobs = blobs;
    t.stride = staged_stride(el);
    t.tail_off = el.blob_bytes - kernels::cpu::kNvfp4Tail;
    t.bounds = bounds;
    t.n = n;
    return t;
}


// Persistent lightweight thread team that sums 1..8 pinned host [T, n_embd] peer reduction buffers into a single
// host buffer in one fused pass so GPU 0 pays only 1x PCIe RX instead of P x PCIe RX.
class HostSummer {
public:
    HostSummer() = default;
    ~HostSummer() { stop(); }
    HostSummer(const HostSummer&) = delete;
    HostSummer& operator=(const HostSummer&) = delete;

    void start(int threads) {
        if (!workers_.empty() || threads <= 1) return;
        n_threads_ = threads;
        quit_ = false;
        epoch_ = 0;
        workers_.reserve((size_t) (threads - 1));
        for (int t = 1; t < threads; ++t) {
            workers_.emplace_back([this, t] { worker_loop(t); });
        }
    }
    void stop() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        for (std::thread& th : workers_)
            if (th.joinable()) th.join();
        workers_.clear();
        n_threads_ = 1;
    }
    void sum(float* dst, const float* const* srcs, int k, size_t n) {
        if (k <= 0 || n == 0) return;
        if (workers_.empty() || n < 65536) {
            run_slice(dst, srcs, k, 0, n);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            dst_ = dst;
            for (int j = 0; j < k; ++j) srcs_[j] = srcs[j];
            k_ = k;
            n_ = n;
            done_.store(0, std::memory_order_relaxed);
            ++epoch_;
        }
        cv_.notify_all();
        const size_t chunk = (n + (size_t) n_threads_ - 1) / (size_t) n_threads_;
        run_slice(dst, srcs, k, 0, std::min(n, chunk));
        const int need = n_threads_ - 1;
        while (done_.load(std::memory_order_acquire) < need) {
            std::unique_lock<std::mutex> lk(done_mu_);
            done_cv_.wait(lk, [&] { return done_.load(std::memory_order_acquire) >= need; });
        }
    }

private:
    static void run_slice(float* __restrict__ dst, const float* const* srcs, int k, size_t lo, size_t hi) {
        if (lo >= hi) return;
        if (k == 1) {
            std::memcpy(dst + lo, srcs[0] + lo, (hi - lo) * sizeof(float));
        } else if (k == 2) {
            const float* __restrict__ a = srcs[0];
            const float* __restrict__ b = srcs[1];
            for (size_t i = lo; i < hi; ++i) dst[i] = a[i] + b[i];
        } else if (k == 3) {
            const float* __restrict__ a = srcs[0];
            const float* __restrict__ b = srcs[1];
            const float* __restrict__ c = srcs[2];
            for (size_t i = lo; i < hi; ++i) dst[i] = (a[i] + b[i]) + c[i];
        } else if (k == 4) {
            const float* __restrict__ a = srcs[0];
            const float* __restrict__ b = srcs[1];
            const float* __restrict__ c = srcs[2];
            const float* __restrict__ d = srcs[3];
            for (size_t i = lo; i < hi; ++i) dst[i] = (a[i] + b[i]) + (c[i] + d[i]);
        } else {
            for (size_t i = lo; i < hi; ++i) {
                float s = srcs[0][i];
                for (int j = 1; j < k; ++j) s += srcs[j][i];
                dst[i] = s;
            }
        }
    }
    void worker_loop(int tid) {
        uint64_t seen = 0;
        for (;;) {
            float* dst = nullptr;
            const float* srcs[PeerAccs::kMax] = {};
            int k = 0;
            size_t n = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return quit_ || epoch_ != seen; });
                if (quit_) return;
                seen = epoch_;
                dst = dst_;
                k = k_;
                n = n_;
                for (int j = 0; j < k; ++j) srcs[j] = srcs_[j];
            }
            const size_t chunk = (n + (size_t) n_threads_ - 1) / (size_t) n_threads_;
            const size_t lo = std::min(n, (size_t) tid * chunk);
            const size_t hi = std::min(n, lo + chunk);
            run_slice(dst, srcs, k, lo, hi);
            if (done_.fetch_add(1, std::memory_order_release) + 1 >= n_threads_ - 1) {
                std::lock_guard<std::mutex> lk(done_mu_);
                done_cv_.notify_one();
            }
        }
    }

    int n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_, done_mu_;
    std::condition_variable cv_, done_cv_;
    bool quit_ = false;
    uint64_t epoch_ = 0;
    std::atomic<int> done_{0};
    float* dst_ = nullptr;
    const float* srcs_[PeerAccs::kMax] = {};
    int k_ = 0;
    size_t n_ = 0;
};

// Process-lifetime pool for multi-peer pinned portable host buffers and HostSummer so consecutive prompts
// reuse the ~1.5 GiB pinned allocation instead of paying ~650 ms cudaHostAlloc overhead on every prompt.
class MultiPeerHostPool {
public:
    static MultiPeerHostPool& instance() {
        static auto* inst = new MultiPeerHostPool();   // intentional leak: avoid cudaFreeHost after CUDA teardown
        return *inst;
    }

    static HostSummer& summer() {
        static HostSummer s;
        return s;
    }

    bool acquire_act(size_t xq_bytes, size_t w_bytes, void* (&h_xq)[2], float* (&h_w)[2]) {
        std::lock_guard<std::mutex> lk(mu_);
        auto grow = [](void*& p, size_t& cap, size_t need) -> bool {
            if (p && cap >= need) return true;
            void* np = nullptr;
            if (cudaHostAlloc(&np, need, cudaHostAllocPortable) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (p) cudaFreeHost(p);
            p = np;
            cap = need;
            return true;
        };
        for (int i = 0; i < 2; ++i) {
            if (!grow(xq_[i], xq_cap_[i], xq_bytes) || !grow(w_[i], w_cap_[i], w_bytes)) return false;
            h_xq[i] = xq_[i];
            h_w[i] = (float*) w_[i];
        }
        return true;
    }

    bool acquire_red(int P, size_t acc_bytes, std::vector<float*>& h_acc, float* (&h_acc_sum)[2]) {
        std::lock_guard<std::mutex> lk(mu_);
        auto grow = [](void*& p, size_t& cap, size_t need) -> bool {
            if (p && cap >= need) return true;
            void* np = nullptr;
            if (cudaHostAlloc(&np, need, cudaHostAllocPortable) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (p) cudaFreeHost(p);
            p = np;
            cap = need;
            return true;
        };
        for (int i = 0; i < 2; ++i) {
            if (!grow(acc_sum_[i], acc_sum_cap_[i], acc_bytes)) return false;
            h_acc_sum[i] = (float*) acc_sum_[i];
        }
        h_acc.assign((size_t) P, nullptr);
        for (int c = 0; c < P; ++c) {
            if (!grow(acc_[c], acc_cap_[c], acc_bytes)) return false;
            h_acc[(size_t) c] = (float*) acc_[c];
        }
        const int hw = (int) std::thread::hardware_concurrency();
        const int n_sum = std::clamp(hw / 4, 4, 16);
        summer().start(n_sum);
        return true;
    }

private:
    std::mutex mu_;
    void* xq_[2] = {nullptr, nullptr};
    size_t xq_cap_[2] = {0, 0};
    void* w_[2] = {nullptr, nullptr};
    size_t w_cap_[2] = {0, 0};
    void* acc_[PeerAccs::kMax] = {};
    size_t acc_cap_[PeerAccs::kMax] = {};
    void* acc_sum_[2] = {nullptr, nullptr};
    size_t acc_sum_cap_[2] = {0, 0};
};

}  // namespace prefill_ffn_detail
using namespace prefill_ffn_detail;

class PrefillFfnImpl final : public PrefillFfn {
public:
    PrefillFfnImpl(const DsModel& m, LayerOps& ops, int cap, int card)
        : m_(m), g_(m.geo()), ops_(ops), cap_(cap), device_(m.card_device(card)), tier_lo_(m.tier_lo(card)) {}
    // prefill_ffn.cpp
    ~PrefillFfnImpl() override;
    bool init(std::string& err);
    void chunk_layers(const std::vector<int>& tokens) override;
    bool prepare_routed(int il, int T, const int32_t* ids, void* stream, const float* x, std::string& err) override;
    bool routed(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, void* stream,
                std::string& err) override;
    bool shared(int il, int T, const float* x, float* out, void* stream, std::string& err) override;
    void set_split_share(prefill::PeerShare* share, const prefill::ShareRates& rates) override;
    void set_split_stq(StqPeerPrefill* peer, const prefill::ShareRates& rates) override;
    bool dense_rows(const void* w, int type, int rows, int cols, const float* x, int T, float* out, void* stream) override;
private:
    // prefill_ffn_stq.cpp
    bool routed_stq(int il, int T, const float* x, bool x_pre_staged, const float* w, float* out,
                    cudaStream_t st, std::string& err);

    struct ActivePeer {
        int card = -1;
        prefill::PeerShare* sh = nullptr;
        bool host_reduce = false;
    };

    struct Share {
        CpuRows cpu;
        int64_t cpu_at = 0;                      // the CPU rows' first row in the layer's rows
        std::vector<ActivePeer> peers;           // active peer shares launched for this layer (1 or up to P)
        PeerAccs peer_accs;                      // pre-reduced [T, n_embd] buffers on main (direct or host-summed)
        float* host_sum_dst = nullptr;           // destination in rows_ for 1-shot H2D of host-summed peer reductions
        int host_sum_buf = 0;
        int host_sum_T = 0;
        bool used_shared_xq = false;             // true when s_xq_ already quantized x -> xq_tok_ for this layer
        void* peer_stream = nullptr;
        std::thread cpu_thread;
        void join() {
            if (cpu_thread.joinable()) cpu_thread.join();
        }
        ~Share() {
            join();
            for (const ActivePeer& ap : peers) {
                if (!ap.sh) continue;
                std::string ignored;
                if (ap.host_reduce) (void) ap.sh->join_host_reduce(ignored);
                else (void) ap.sh->join(peer_stream, ignored);
            }
            peers.clear();
        }
    };

    // Orders the main stream behind the peer card's row copies when routed_stq leaves through an early return: the
    // weighted sum must not read rows the second card has not delivered yet. Analogous to Share::~Share().
    struct StqPeerGuard {
        StqPeerPrefill* sp = nullptr;
        void* stream = nullptr;
        bool armed = false;
        ~StqPeerGuard() {
            if (!armed) return;
            armed = false;
            std::string ignored;
            (void) sp->join(stream, ignored);
        }
        void disarm() { armed = false; }
    };
    // prefill_ffn_ahead.cpp
    StqPeerPrefill* stq_peer_for(int tl) const;
    const prefill::ShareRates* stq_share_rates_for(int tl) const;
    prefill::PeerShare* active_share(int tl) const;

    bool has_share() const { return (tier_ && tier_->peer_share()) || split_share_ != nullptr; }
    bool multi_peer() const { return !split_share_ && tier_ && tier_->peer_share_count() >= 2; }
    void ensure_multi_peer();
    bool broadcast_shared_act(int il, int T, int buf, const float* x, const float* w, cudaStream_t st,
                              void* input_ready_event, prefill::PeerShare::SharedAct& out_act, std::string& err);
    bool finish_host_reduce(const std::vector<ActivePeer>& peers, int buf, int T, float* sum_dst, cudaStream_t st,
                            PeerAccs& accs, std::string& err);
    void plan_multi_peer_counts(int tl, int T, int ram_count, double rows_per_ram, int64_t main_home_rows,
                                double main_file_bytes, const std::vector<int64_t>& peer_home_rows, bool use_main_lead,
                                bool use_peer_lead, std::vector<int>& peer_takes) const;
    prefill::PeerShare::Layer share_layer(int il) const;
    bool start_peer_on(prefill::PeerShare* sh, int il, int T, const float* x, const float* w,
                       const std::vector<std::vector<int32_t>>& by, const std::vector<int>& peer, int64_t at,
                       int64_t& end, int32_t* map_h, const float*& peer_acc, bool& used_host_red, void* stream,
                       std::string& err, void* input_ready_event = nullptr,
                       const prefill::PeerShare::SharedAct* shared_act = nullptr, float* host_acc_dst = nullptr);
    bool start_peer(int il, int T, const float* x, const float* w, const std::vector<std::vector<int32_t>>& by,
                    const std::vector<int>& peer, int64_t at, int64_t& end, int32_t* map_h, const float*& peer_acc,
                    void* stream, std::string& err, void* input_ready_event = nullptr);
    std::vector<int> peer_order(int tl, int card = 0) const;
    void prepare_peer(int il);
    int peer_count(int layer, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes, int64_t peer_rows,
                   int tokens = 0, bool use_lead = false) const;
    bool plan_share(int il, int T, const float* x, const float* w, const std::vector<std::vector<int32_t>>& by,
                    std::vector<int>& used, Share& s, int32_t* map_h, void* stream, std::string& err,
                    void* input_ready_event = nullptr);
    bool finish_share(Share& s, void* stream, std::string& err);
    void plan_peer(bool main_lead = true);
    bool start_ahead();
    void release_done(bool wait_oldest);
    bool wait_ready(int64_t seq, std::string& err);
    bool ahead_buffers();
    bool issue_next(std::string& err);
    bool routed_ahead(int il, int T, const float* x, const float* w, float* out, cudaStream_t st,
                      std::string& err, cudaEvent_t input_ready);
    void stop_prefetch();
    void prefetch_loop(int nl);
    // prefill_ffn.cpp
    bool stage_next(int il, std::string& err);
    void dense(const DevTensor* w, int rows, int cols, const void* xq, int nc, float* dst, void* stream);

    template <class P>
    bool dev(P*& p, size_t bytes) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
        dev_.push_back(v);
        p = (P*) v;
        return true;
    }

    template <class P>
    bool pin(P*& p, size_t bytes) {
        void* v = nullptr;
        if (cudaMallocHost(&v, bytes) != cudaSuccess) return false;
        pinned_.push_back(v);
        p = (P*) v;
        return true;
    }

    template <class P>
    bool pin_portable(P*& p, size_t bytes) {
        void* v = nullptr;
        if (cudaHostAlloc(&v, bytes, cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        pinned_.push_back(v);
        p = (P*) v;
        return true;
    }

    const DsModel& m_;
    const Geometry& g_;
    LayerOps& ops_;
    core::ExpertTier* tier_ = nullptr;
    bool tier_tried_ = false;
    prefill::PeerShare* split_share_ = nullptr;
    prefill::ShareRates split_rates_{};
    StqPeerPrefill* split_stq_ = nullptr;
    prefill::ShareRates split_stq_rates_{};
    struct Stage {
        uint8_t *blobs = nullptr, *host = nullptr;
        int32_t* tok = nullptr;
        const void **w_gu = nullptr, **w_dn = nullptr;
        const void **h_w_gu = nullptr, **h_w_dn = nullptr;
        cudaEvent_t copied = nullptr, done = nullptr;
    };
    Stage stage_[2];
    prefillp::EarlyExperts early_;
    int early_layer_ = -1;
    std::vector<std::vector<int>> recent_;   // first main-card experts of each layer in the previous chunk
    cudaStream_t copy_ = nullptr, ids_st_ = nullptr;
    cudaEvent_t ids_ev_in_ = nullptr, ids_ev_out_ = nullptr, x_f16_ev_ = nullptr;
    int ids_staged_layer_ = -1, ids_staged_tokens_ = 0;
    bool ids_x_f16_ready_ = false;
    uint64_t launch_ = 0;
    bool ahead_ = false, ahead_primed_ = false, ahead_ready_ = false;
    int run_layers_ = 0;
    std::vector<int> layer_tokens_;                 // [layer] the chunk's tokens through it
    std::vector<std::vector<int8_t>> on_peer_;      // [layer][expert] -1 = main, 0..P-1 = peer share index
    // Multi-peer shared activation broadcast & host-side fused peer-reduction resources (lazy init when P >= 2).
    bool mp_init_ = false, mp_shared_act_ = false, mp_host_reduce_ = false;
    cudaStream_t s_xq_ = nullptr, s_ret_ = nullptr;
    cudaEvent_t ev_xq_quant_ = nullptr, ev_xq_src_ = nullptr, ev_ret_ready_ = nullptr;
    cudaEvent_t ev_xq_ready_[2] = {nullptr, nullptr}, ev_ret_done_[2] = {nullptr, nullptr};
    void* h_xq_[2] = {nullptr, nullptr};
    float* h_w_[2] = {nullptr, nullptr};
    std::vector<float*> h_acc_;
    float* h_acc_sum_[2] = {nullptr, nullptr};
    bool mp_buf_used_[2][PeerAccs::kMax] = {};
    bool mp_logged_ = false;
    int64_t issued_ = 0, consumed_ = 0;
    Stage dstage_[prefillp::kAheadSlots];
    int32_t *tok_all_ = nullptr, *bnd_all_ = nullptr;
    // read-ahead of the experts that only the file has
    std::thread pf_th_;
    std::mutex pf_mu_;
    std::condition_variable pf_cv_;
    int64_t pf_ready_ = 0, pf_released_ = 0;   // ring pieces read; pieces whose copies are done
    bool pf_on_ = false, pf_stop_ = false, pf_failed_ = false;
    uint8_t* ring_ = nullptr;                  // the tier's PromptHost ring
    int64_t ring_pieces_ = 0;
    std::deque<std::pair<cudaEvent_t, int64_t>> pf_out_;   // copies out of the ring in flight: event, pieces done after it
    std::vector<cudaEvent_t> pf_events_;                  // events free for reuse
    std::vector<std::vector<int32_t>> pf_idx_;
    std::vector<std::vector<int>> pf_list_;
    std::vector<int64_t> pf_base_;             // [layer] the ring order's first piece of the layer
    int cap_;
    const int device_;    // the card this runs on (the main device with one card)
    const int tier_lo_;   // the global layer its tier's layer 0 covers: a tier call's index is il - tier_lo_
    int64_t max_rows_ = 0;               // (token, slot) rows one launch handles
    size_t slot_ = 0;
    std::vector<void*> dev_, pinned_;
    void *xq1_ = nullptr, *xq2_ = nullptr, *xq_tok_ = nullptr;
    uint16_t* x_f16_ = nullptr;
    int32_t *ident_ = nullptr, *sbnd_ = nullptr;
    float *gu_ = nullptr, *rows_ = nullptr;
    int32_t* map_ = nullptr;                 // [pair] the row of the layer's rows that holds it
    int32_t *h_ids_ = nullptr, *h_tok_[2] = {nullptr, nullptr}, *h_map_[2] = {nullptr, nullptr}, *h_bnd_[2] = {nullptr, nullptr};
    cudaEvent_t h_done_[2] = {nullptr, nullptr};
    basalt::prefill::mmq::Context ctx_;
    bool has_stq_ = false, all_stq_ = false;
    cublasHandle_t blas_ = nullptr;
    cudaStream_t dq_st_ = nullptr;
    uint16_t *dq_gu_[2] = {nullptr, nullptr}, *dq_dn_[2] = {nullptr, nullptr};
    cudaEvent_t dq_done_[2] = {nullptr, nullptr}, dq_free_[2] = {nullptr, nullptr};
    void* stq_fused_scr_ = nullptr;
    StqFusedPlan *stq_fused_plan_ = nullptr, *h_fused_plan_ = nullptr;
    uint32_t *stq_v8_plan_ = nullptr, *h_v8_plan_ = nullptr;
    size_t stq_v8_plan_words_ = 0;
    int64_t stq_v8_max_rows_ = 0;
    uint64_t stq_stage_seq_ = 0, stq_dq_seq_ = 0;
    std::vector<std::unique_ptr<StqPeerPrefill>> stq_peers_;   // one per second card (--gpu-mode peer); null where open failed
};

}  // namespace basalt::models::deepseek41
