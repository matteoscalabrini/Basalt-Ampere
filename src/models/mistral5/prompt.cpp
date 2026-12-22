// src/models/mistral5/prompt.cpp - the prompt path's buffers, its borrowing from the tier, its products and the staging
// of the experts off the card (prompt.hpp).
#include "models/mistral5/prompt.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt_iq.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cmath>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

namespace {

constexpr uint64_t kBlasWorkspace = 32ull << 20;

constexpr int kTypeMxfp4 = 39;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kMargin = 256 * kMiB;   // beside the path's own bytes: the products' launch scratch

// A chunk's own bytes in a pass beside chunk 0: its streams and its rows.
uint64_t pass_row_bytes(const Geometry& g) { return (uint64_t) kStreams * g.n_embd * 4 + 2 * 4; }

}  // namespace

static_assert(PromptPath::kMaxChunk == kGridRows, "a grid chunk is one chunk of the prompt path");

PromptPath::PromptPath(Mistral5Model& m) : m_(m), w_(std::make_unique<Work>()) {}

PromptPath::~PromptPath() {
    if (copy_) cudaStreamSynchronize(copy_);
    free_all();
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], staged_, lat_ready_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (copy_) cudaStreamDestroy(copy_);
    const auto& peers = m_.tier()->peers();
    for (size_t c = 0; c < bounce_.st.size(); ++c) {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(peers[c]->device());
        if (bounce_.st[c]) {
            cudaStreamSynchronize(bounce_.st[c]);
            cudaStreamDestroy(bounce_.st[c]);
        }
        for (int b = 0; b < 2; ++b)
            if (bounce_.out[c * 2 + b]) cudaEventDestroy(bounce_.out[c * 2 + b]);
        cudaSetDevice(prev);
    }
    if (bounce_.host) cudaFreeHost(bounce_.host);
}

bool PromptPath::open_bounce(std::string& err) {
    core::ExpertTier* tier = m_.tier();
    if (!tier || tier->peers().empty() || tier->peer_homes() <= 0) return true;
    const auto& peers = tier->peers();
    bounce_.st.assign(peers.size(), nullptr);
    bounce_.out.assign(peers.size() * 2, nullptr);
    int prev = 0;
    cudaGetDevice(&prev);
    bool ok = true;
    for (size_t c = 0; c < peers.size() && ok; ++c) {
        cudaSetDevice(peers[c]->device());
        ok = cudaStreamCreateWithFlags(&bounce_.st[c], cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2 + 1], cudaEventDisableTiming) == cudaSuccess;
    }
    cudaSetDevice(prev);
    // a second card whose memory the main card reaches, and the other way: its experts are copied card to card in one hop in
    // place of two through the bounce. Peer access is enabled here for each pair that allows it.
    direct_.assign(peers.size(), 0);
    const auto reach = [&](int from, int to) {
        int can = 0;
        if (cudaDeviceCanAccessPeer(&can, from, to) != cudaSuccess || !can) {
            cudaGetLastError();
            return false;
        }
        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(from);
        const cudaError_t e = cudaDeviceEnablePeerAccess(to, 0);
        cudaGetLastError();
        cudaSetDevice(cur);
        return e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled;
    };
    for (size_t c = 0; c < peers.size(); ++c)
        direct_[c] = reach(m_.device(), peers[c]->device()) && reach(peers[c]->device(), m_.device()) &&
                     core::peer_copy_verified(peers[c]->device(), copy_);
    basalt::log::info("basalt mistral5", "the prompt's staging copies the experts of %d of %zu second cards card to card, the others through the host",
                      (int) std::count(direct_.begin(), direct_.end(), 1), peers.size());
    const size_t bytes = (size_t) 2 * tier->peer_homes() * m_.stage_slot();
    if (!ok || cudaHostAlloc((void**) &bounce_.host, bytes, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        bounce_.host = nullptr;
        err = "cannot pin the prompt's bounce of the second card's experts (" + std::to_string(bytes >> 20) + " MiB)";
        return false;
    }
    bounce_.n = tier->peer_homes();
    // Probe each direct peer's pinned H2D bandwidth (~2 ms total) to balance RAM expert streaming across x16/x8 links.
    peer_bw_.assign(peers.size(), 1.0f);
    const size_t probe_bytes = std::min<size_t>(16ull << 20, bytes);
    if (probe_bytes >= (4ull << 20)) {
        std::string bw_msg;
        for (size_t c = 0; c < peers.size(); ++c) {
            if (!direct_[c]) continue;
            cudaSetDevice(peers[c]->device());
            void* tmp = nullptr;
            if (cudaMalloc(&tmp, probe_bytes) == cudaSuccess) {
                cudaMemcpyAsync(tmp, bounce_.host, probe_bytes, cudaMemcpyHostToDevice, bounce_.st[c]);
                cudaStreamSynchronize(bounce_.st[c]);
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < 3; ++it)
                    cudaMemcpyAsync(tmp, bounce_.host, probe_bytes, cudaMemcpyHostToDevice, bounce_.st[c]);
                cudaStreamSynchronize(bounce_.st[c]);
                const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                const float gbs = dt > 1e-6 ? (float) ((3.0 * (double) probe_bytes / 1e9) / dt) : 1.0f;
                peer_bw_[c] = std::max(1.0f, gbs);
                cudaFree(tmp);
            } else {
                cudaGetLastError();
            }
            if (!bw_msg.empty()) bw_msg += " ";
            bw_msg += "dev" + std::to_string(peers[c]->device()) + "=" + std::to_string((int) std::lround(peer_bw_[c])) + "GB/s";
        }
        cudaSetDevice(prev);
        if (!bw_msg.empty())
            basalt::log::info("basalt mistral5", "peer H2D link probe: %s", bw_msg.c_str());
    }
    return true;
}

bool PromptPath::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create the prompt's copy stream";
        return false;
    }
    for (cudaEvent_t* e : {&copied_[0], &copied_[1], &done_[0], &done_[1], &staged_, &lat_ready_})
        if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the prompt's events";
            return false;
        }
    if (cudaHostAlloc((void**) &io_h_, (size_t) 2 * kMaxChunk * 4, cudaHostAllocDefault) != cudaSuccess) {
        io_h_ = nullptr;
        err = "cannot pin the prompt's staging";
        return false;
    }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "cannot open cuBLAS for the prompt path";
        return false;
    }
    blas_ = h;
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    // The MTP layer runs on the window path. Its MXFP4 weights do not require full-layer prompt staging.
    const auto& layers = m_.pack().experts;
    selective_ = !m_.tier()->peer() && std::none_of(layers.begin(), layers.begin() + m_.geo().n_moe, [](const ExpertLayer& e) {
        return e.gu_type == kTypeMxfp4 && e.d_type == kTypeMxfp4;
    });
    return open_bounce(err);
}

// The bytes of the buffers alloc_all takes (the staging apart).
uint64_t PromptPath::buffer_bytes(const Geometry& g, int64_t context, int rows) {
    const int64_t R = rows, P = R * g.n_used, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);   // mx8's widest input
    Work w;
    uint64_t sum = 0;
    work_layout(w, g, rows, context, nullptr, &sum);
    sum += mx::act_bytes(R, wide);
    // Keep placement stable by budgeting the optional expert IDs even when the prompt omits them.
    sum += 16 + bk::moe_sort_scratch((int) P, g.n_expert) + 2 * (uint64_t) (g.n_expert + 1) * 4 + 3 * (uint64_t) P * 4 + 6 * 256;
    sum += mx::act_bytes(R, LT);
    sum += 2 * (uint64_t) g.n_moe * g.n_expert * sizeof(void*);
    sum += (uint64_t) (2 + kMaxPeers) * (uint64_t) P * sizeof(int32_t) + (uint64_t) g.n_moe * g.n_expert + 256;
    sum += (uint64_t) R * g.n_embd * 2 + kBlasWorkspace;
    return sum + 32 * kMiB;   // the allocations' granules
}

uint64_t PromptPath::reserve_bytes(const Geometry& g, int64_t context) {
    return buffer_bytes(g, context, kHomeChunk) + kMargin;
}

uint64_t PromptPath::work_bytes(int rows) const { return buffer_bytes(m_.geo(), m_.context(), rows); }

cudaError_t PromptPath::alloc_all() {
    const Geometry& g = m_.geo();
    const int64_t R = rows_, P = R * g.n_used, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);   // mx8's widest input
    bool ok = work_layout(*w_, g, rows_, m_.context(), &bufs_, nullptr);
    const auto a = [&](size_t b) { return core::device_take(bufs_, b, ok); };
    xq_ = a(mx::act_bytes(R, wide));
    bounds1_ = (int32_t*) a(8);
    blk1_ = (int32_t*) a(8);
    eb_.sort_scr = a(bk::moe_sort_scratch((int) P, g.n_expert));
    eb_.bounds = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    eb_.tok = (int32_t*) a((size_t) P * 4), eb_.dst = (int32_t*) a((size_t) P * 4);
    eb_.xq_h = w_->proj;
    eb_.blk = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    xq_lat_ = a(mx::act_bytes(R, LT));
    up_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    dn_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    ids_main_ = (int32_t*) a((size_t) P * sizeof(int32_t));
    ids_peer_ = (int32_t*) a((size_t) P * sizeof(int32_t));
    const int np = m_.tier() ? std::min<int>((int) m_.tier()->peers().size(), kMaxPeers) : 0;
    for (int c = 0; c < kMaxPeers; ++c) ids_peers_[c] = c < np ? (int32_t*) a((size_t) P * sizeof(int32_t)) : nullptr;
    is_peer_tab_ = (uint8_t*) a((size_t) g.n_moe * g.n_expert);
    xb_ = (uint16_t*) a((size_t) R * g.n_embd * 2);
    blas_ws_ = a(kBlasWorkspace);
    if (!ok) {
        const cudaError_t status = cudaGetLastError();
        return status == cudaSuccess ? cudaErrorUnknown : status;
    }
    plan_rows_ = 0;
    return cudaSuccess;
}

uint64_t PromptPath::peer_pf_bytes(int rows) const {
    const Geometry& g = m_.geo();
    const int64_t P = (int64_t) rows * g.n_used;
    uint64_t sum = mx::act_bytes(rows, g.n_latent);
    sum += mx::act_bytes(P, g.n_ff_exp);
    sum += (uint64_t) P * sizeof(int32_t);
    sum += bk::moe_sort_scratch((int) P, g.n_expert) + 2 * (uint64_t) (g.n_expert + 1) * 4 + 3 * (uint64_t) P * 4;
    sum += 2 * (uint64_t) g.n_moe * g.n_expert * sizeof(void*);
    return sum + 32 * kMiB;
}

void PromptPath::free_peer_pf() {
    for (PeerPrefill& pf : peer_pf_) {
        if (pf.device < 0) continue;
        cudaSetDevice(pf.device);
        if (pf.st) cudaStreamSynchronize(pf.st);
        if (pf.copy_st) cudaStreamSynchronize(pf.copy_st);
        if (pf.staging) cudaFree(pf.staging);
        for (void* p : pf.bufs) cudaFree(p);
        pf.bufs.clear();
        for (int i = 0; i < kMaxPeerRing; ++i) {
            if (pf.copied[i]) cudaEventDestroy(pf.copied[i]);
            if (pf.done_slot[i]) cudaEventDestroy(pf.done_slot[i]);
        }
        if (pf.done) cudaEventDestroy(pf.done);
        if (pf.copy_st) cudaStreamDestroy(pf.copy_st);
        if (pf.st) cudaStreamDestroy(pf.st);
    }
    cudaSetDevice(m_.device());
    peer_pf_.clear();
    main_dev_cnt_.clear();
    peer_pf_on_ = false;
    peer_ram_pf_on_ = false;
}

bool PromptPath::can_peer_ram_pf(int rows, int min_ring) const {
    const auto* tier = m_.tier();
    if (!tier) return false;
    const auto& peers = tier->peers();
    if (peers.size() < 2 || peers.size() > (size_t) kMaxPeers || direct_.size() != peers.size()) return false;
    for (char d : direct_) if (!d) return false;
    const uint64_t slot = m_.stage_slot();
    const uint64_t need = peer_pf_bytes(rows) + (uint64_t) min_ring * kPeerSlice * slot + 64 * kMiB;
    for (size_t c = 0; c < peers.size(); ++c) {
        cudaSetDevice(peers[c]->device());
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) != cudaSuccess || fb < need) {
            cudaSetDevice(m_.device());
            return false;
        }
    }
    cudaSetDevice(m_.device());
    return true;
}

bool PromptPath::open_peer_ram_pf(int rows, int min_ring, std::vector<const void*>& main_up,
                                  std::vector<const void*>& main_dn, std::vector<uint8_t>& owner_tab) {
    core::ExpertTier* tier = m_.tier();
    if (!tier) return false;
    const auto& peers = tier->peers();
    if (peers.size() < 2 || peers.size() > (size_t) kMaxPeers || direct_.size() != peers.size()) return false;
    for (char d : direct_) if (!d) return false;
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, NL = g.n_moe;
    const int64_t P = (int64_t) rows * g.n_used;
    const uint64_t slot = m_.stage_slot();
    const uint64_t pf_base = peer_pf_bytes(rows);
    std::vector<int> rings(peers.size(), 0);
    for (size_t c = 0; c < peers.size(); ++c) {
        cudaSetDevice(peers[c]->device());
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) != cudaSuccess || fb < pf_base + 64 * kMiB) {
            cudaSetDevice(m_.device());
            return false;
        }
        const uint64_t rem = fb - pf_base - 64 * kMiB;
        rings[c] = std::min(kMaxPeerRing, (int) (rem / ((uint64_t) kPeerSlice * slot)));
        if (rings[c] < min_ring) {
            cudaSetDevice(m_.device());
            return false;
        }
    }
    // Verify every off-card non-peer expert has a host blob
    for (int l = 0; l < NL; ++l)
        for (int e = 0; e < NE; ++e) {
            const auto src = tier->locate(l, e);
            if (!src.dev && !src.peer && !tier->host_blob(l, e)) {
                cudaSetDevice(m_.device());
                return false;
            }
        }
    peer_pf_.resize(peers.size());
    for (size_t c = 0; c < peers.size(); ++c) {
        PeerPrefill& pf = peer_pf_[c];
        pf.device = peers[c]->device();
        pf.ring_n = rings[c];
        cudaSetDevice(pf.device);
        bool ok = cudaStreamCreateWithFlags(&pf.st, cudaStreamNonBlocking) == cudaSuccess &&
                  cudaStreamCreateWithFlags(&pf.copy_st, cudaStreamNonBlocking) == cudaSuccess &&
                  cudaEventCreateWithFlags(&pf.done, cudaEventDisableTiming) == cudaSuccess;
        for (int i = 0; i < pf.ring_n && ok; ++i)
            ok = cudaEventCreateWithFlags(&pf.copied[i], cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&pf.done_slot[i], cudaEventDisableTiming) == cudaSuccess;
        const auto a = [&](size_t b) { return core::device_take(pf.bufs, b, ok); };
        pf.xq_lat = a(mx::act_bytes(rows, g.n_latent));
        pf.ids = (int32_t*) a((size_t) P * sizeof(int32_t));
        pf.eb.sort_scr = a(bk::moe_sort_scratch((int) P, NE));
        pf.eb.bounds = (int32_t*) a((size_t) (NE + 1) * 4);
        pf.eb.tok = (int32_t*) a((size_t) P * 4);
        pf.eb.dst = (int32_t*) a((size_t) P * 4);
        pf.eb.blk = (int32_t*) a((size_t) (NE + 1) * 4);
        pf.eb.xq_h = a(mx::act_bytes(P, g.n_ff_exp));
        pf.up_ptrs = (const void**) a((size_t) NL * NE * sizeof(void*));
        pf.dn_ptrs = (const void**) a((size_t) NL * NE * sizeof(void*));
        const size_t stg_bytes = (size_t) pf.ring_n * kPeerSlice * slot + 4096;
        if (ok) ok = cudaMalloc((void**) &pf.staging, stg_bytes) == cudaSuccess &&
                     cudaMemsetAsync(pf.staging, 0, stg_bytes, pf.copy_st) == cudaSuccess;
        if (!ok) {
            cudaGetLastError();
            free_peer_pf();
            return false;
        }
        pf.layer_slice_beg.assign((size_t) NL, 0);
        pf.layer_slice_end.assign((size_t) NL, 0);
    }
    cudaSetDevice(m_.device());

    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    owner_tab.assign((size_t) NL * NE, 0);
    main_up.assign((size_t) NL * NE, nullptr);
    main_dn.assign((size_t) NL * NE, nullptr);
    main_dev_cnt_.assign((size_t) NL, 0);
    std::vector<std::vector<const void*>> peer_up(peers.size(), std::vector<const void*>((size_t) NL * NE, nullptr));
    std::vector<std::vector<const void*>> peer_dn(peers.size(), std::vector<const void*>((size_t) NL * NE, nullptr));
    int tot_dev = 0, tot_res_peer = 0, tot_ram_peer = 0;

    const bool split_on = tier->peer_split().on();
    for (int l = 0; l < NL; ++l) {
        const int pc = tier->peer_card_index(l);
        std::vector<int> ram_ids;
        ram_ids.reserve(NE);
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source src = tier->locate(l, e);
            if (src.dev) {
                owner_tab[(size_t) l * NE + e] = 0;
                main_up[(size_t) l * NE + e] = src.dev;
                main_dn[(size_t) l * NE + e] = src.dev + L.down_off;
                main_dev_cnt_[(size_t) l]++;
                ++tot_dev;
            } else if (src.peer) {
                const int hc = tier->home_card(l, e);
                if (hc >= 0 && (size_t) hc < peers.size()) {
                    owner_tab[(size_t) l * NE + e] = (uint8_t) (1 + hc);
                    peer_up[(size_t) hc][(size_t) l * NE + e] = src.peer;
                    peer_dn[(size_t) hc][(size_t) l * NE + e] = src.peer + L.down_off;
                    ++tot_res_peer;
                } else {
                    ram_ids.push_back(e);
                }
            } else {
                ram_ids.push_back(e);
            }
        }
        // Distribute this layer's RAM experts across all active peers (all peers when split_on, else != pc),
        // weighted by probed H2D bandwidth.
        std::vector<int> active;
        double wsum = 0.0;
        for (size_t c = 0; c < peers.size(); ++c) {
            if (!split_on && (int) c == pc) continue;
            active.push_back((int) c);
            wsum += (c < peer_bw_.size() ? (double) peer_bw_[c] : 1.0);
        }
        size_t pos = 0;
        for (size_t idx = 0; idx < active.size(); ++idx) {
            const int c = active[idx];
            PeerPrefill& pf = peer_pf_[(size_t) c];
            pf.layer_slice_beg[(size_t) l] = (int) pf.slices.size();
            const double wc = (size_t) c < peer_bw_.size() ? (double) peer_bw_[(size_t) c] : 1.0;
            size_t take = (idx + 1 == active.size()) ? (ram_ids.size() - pos)
                                                     : (size_t) std::llround((double) ram_ids.size() * (wc / wsum));
            take = std::min(take, ram_ids.size() - pos);
            int cur_e0 = 0;
            for (size_t j = 0; j < take; j += kPeerSlice) {
                const size_t j1 = std::min(take, j + kPeerSlice);
                const bool is_last = (j1 == take);
                const int gi = (int) pf.slices.size();
                const int sl = gi % pf.ring_n;
                PeerSlice ps;
                ps.layer = l;
                if (split_on) {
                    ps.e0 = cur_e0;
                    const int e_end = is_last ? NE : (ram_ids[pos + j1 - 1] + 1);
                    ps.cnt = e_end - ps.e0;
                    cur_e0 = e_end;
                } else {
                    ps.e0 = ram_ids[pos + j];
                    ps.cnt = ram_ids[pos + j1 - 1] - ps.e0 + 1;
                }
                ps.list.reserve(j1 - j);
                for (size_t m = j; m < j1; ++m) {
                    const int e = ram_ids[pos + m];
                    const int k = (int) (m - j);
                    owner_tab[(size_t) l * NE + e] = (uint8_t) (1 + c);
                    uint8_t* dev_ptr = pf.staging + ((size_t) sl * kPeerSlice + k) * slot;
                    peer_up[(size_t) c][(size_t) l * NE + e] = dev_ptr;
                    peer_dn[(size_t) c][(size_t) l * NE + e] = dev_ptr + L.down_off;
                    Staged sx{k, tier->host_blob(l, e), m_.pack().experts[(size_t) l].blob_bytes};
                    sx.batch = sx.host && tier->pinned_blob(l, e) != nullptr;
                    ps.list.push_back(sx);
                    ++tot_ram_peer;
                }
                pf.slices.push_back(std::move(ps));
            }
            pf.layer_slice_end[(size_t) l] = (int) pf.slices.size();
            pos += take;
        }
    }

    for (size_t c = 0; c < peers.size(); ++c) {
        PeerPrefill& pf = peer_pf_[c];
        cudaSetDevice(pf.device);
        const bool ok =
            cudaMemcpyAsync((void*) pf.up_ptrs, peer_up[c].data(), peer_up[c].size() * sizeof(void*), cudaMemcpyHostToDevice, pf.st) == cudaSuccess &&
            cudaMemcpyAsync((void*) pf.dn_ptrs, peer_dn[c].data(), peer_dn[c].size() * sizeof(void*), cudaMemcpyHostToDevice, pf.st) == cudaSuccess &&
            cudaStreamSynchronize(pf.st) == cudaSuccess &&
            cudaStreamSynchronize(pf.copy_st) == cudaSuccess;
        if (!ok) {
            cudaGetLastError();
            free_peer_pf();
            return false;
        }
    }
    cudaSetDevice(m_.device());
    peer_pf_on_ = true;
    peer_ram_pf_on_ = true;
    basalt::log::info("basalt mistral5",
                      "prompt path: 5-GPU peer RAM offload active (%zu peers, ring=%d x %d experts/peer = %.0f MiB/peer, dev=%d res_peer=%d ram_peer=%d, ZERO GPU0 RAM copies)",
                      peers.size(), rings[0], kPeerSlice, (double) ((size_t) rings[0] * kPeerSlice * slot) / 1048576.0,
                      tot_dev, tot_res_peer, tot_ram_peer);
    return true;
}

void PromptPath::issue_peer_slice(int c, int gi) {
    PeerPrefill& pf = peer_pf_[(size_t) c];
    const PeerSlice& ps = pf.slices[(size_t) gi];
    const int sl = gi % pf.ring_n;
    const uint64_t slot = m_.stage_slot();
    cudaSetDevice(pf.device);
    cudaStreamWaitEvent(pf.copy_st, pf.done_slot[sl], 0);
    for (const Staged& x : ps.list) {
        uint8_t* to = pf.staging + ((size_t) sl * kPeerSlice + x.k) * slot;
        if (x.batch) {
            batch_dst_.push_back(to);
            batch_src_.push_back(x.host);
            batch_len_.push_back(x.bytes);
        } else {
            cudaMemcpyAsync(to, x.host, x.bytes, cudaMemcpyHostToDevice, pf.copy_st);
        }
    }
    flush_copies(cudaMemcpyHostToDevice, pf.copy_st);
    cudaEventRecord(pf.copied[sl], pf.copy_st);
    cudaSetDevice(m_.device());
}

bool PromptPath::open_peer_pf(int rows, const std::vector<const void*>& peer_up, const std::vector<const void*>& peer_dn) {
    const auto& peers = m_.tier()->peers();
    if (peers.empty() || direct_.size() != peers.size()) return false;
    for (char d : direct_) if (!d) return false;
    const uint64_t need = peer_pf_bytes(rows) + 48 * kMiB;
    for (size_t c = 0; c < peers.size(); ++c) {
        cudaSetDevice(peers[c]->device());
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) != cudaSuccess || fb < need) {
            basalt::log::info("basalt mistral5", "peer-GPU prefill skipped: peer %zu (dev %d) has %.0f MiB free, need %.0f MiB",
                              c, peers[c]->device(), (double) fb / 1048576.0, (double) need / 1048576.0);
            cudaSetDevice(m_.device());
            return false;
        }
    }
    const Geometry& g = m_.geo();
    const int64_t P = (int64_t) rows * g.n_used;
    const int NE = g.n_expert, NL = g.n_moe;
    peer_pf_.resize(peers.size());
    for (size_t c = 0; c < peers.size(); ++c) {
        PeerPrefill& pf = peer_pf_[c];
        pf.device = peers[c]->device();
        cudaSetDevice(pf.device);
        bool ok = cudaStreamCreateWithFlags(&pf.st, cudaStreamNonBlocking) == cudaSuccess &&
                  cudaEventCreateWithFlags(&pf.done, cudaEventDisableTiming) == cudaSuccess;
        const auto a = [&](size_t b) { return core::device_take(pf.bufs, b, ok); };
        pf.xq_lat = a(mx::act_bytes(rows, g.n_latent));
        pf.ids = (int32_t*) a((size_t) P * sizeof(int32_t));
        pf.eb.sort_scr = a(bk::moe_sort_scratch((int) P, NE));
        pf.eb.bounds = (int32_t*) a((size_t) (NE + 1) * 4);
        pf.eb.tok = (int32_t*) a((size_t) P * 4);
        pf.eb.dst = (int32_t*) a((size_t) P * 4);
        pf.eb.blk = (int32_t*) a((size_t) (NE + 1) * 4);
        pf.eb.xq_h = a(mx::act_bytes(P, g.n_ff_exp));
        pf.up_ptrs = (const void**) a((size_t) NL * NE * sizeof(void*));
        pf.dn_ptrs = (const void**) a((size_t) NL * NE * sizeof(void*));
        if (ok) {
            ok = cudaMemcpyAsync((void*) pf.up_ptrs, peer_up.data(), peer_up.size() * sizeof(void*), cudaMemcpyHostToDevice, pf.st) == cudaSuccess &&
                 cudaMemcpyAsync((void*) pf.dn_ptrs, peer_dn.data(), peer_dn.size() * sizeof(void*), cudaMemcpyHostToDevice, pf.st) == cudaSuccess &&
                 cudaStreamSynchronize(pf.st) == cudaSuccess;
        }
        if (!ok) {
            cudaGetLastError();
            free_peer_pf();
            return false;
        }
    }
    cudaSetDevice(m_.device());
    peer_pf_on_ = true;
    basalt::log::info("basalt mistral5",
                      "prompt path: peer-GPU prefill active on %zu peer cards (%.0f MiB/peer, zero peer weight copies)",
                      peers.size(), (double) peer_pf_bytes(rows) / 1048576.0);
    return true;
}

void PromptPath::free_all() {
    free_peer_pf();
    for (void* p : bufs_) cudaFree(p);
    bufs_.clear();
    if (file_buf_) cudaFreeHost(file_buf_);
    file_buf_ = nullptr;
    if (staging_) cudaFree(staging_);
    staging_ = nullptr;
    stage_n_ = 0;
    slice_size_ = 0;
    slice_ram_.clear();
    ids_main_ = nullptr;
    ids_peer_ = nullptr;
    for (int c = 0; c < kMaxPeers; ++c) ids_peers_[c] = nullptr;
    is_peer_tab_ = nullptr;
    *w_ = Work{};
    eb_ = ExpertBufs{};
    pass_streams_.clear();
    pass_io_.clear();
    hold_ = false;
}

int PromptPath::pass_limit() const { return selective_ ? 1 : kPassChunks; }

void PromptPath::use(int s) {
    w_->streams = pass_streams_[(size_t) s];
    w_->io = pass_io_[(size_t) s];
}

bool PromptPath::begin(cudaStream_t st, int rows, bool& windows, std::string& err) {
    // the buffers' rows: the read's, in steps of kMinChunk, at most kMaxChunk
    if (!began_) fit_ = kMaxChunk;   // a fresh read tries the widest buffers again
    const int want = std::min(fit_, (std::max(rows, 1) + kMinChunk - 1) / kMinChunk * kMinChunk);
    if (began_ && rows_ >= want) return true;
    if (began_ && !end(st, err)) return false;
    rows_ = want;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NE = g.n_expert, NL = g.n_moe;
    const uint64_t slot = m_.stage_slot();
    if (cudaStreamSynchronize(st) != cudaSuccess || !m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) {
        if (err.empty()) err = "the session stream failed";
        return false;
    }
    tier->settle();
    const auto fallback = [&] {
        free_all();
        if (!restore_tier(st, err)) return false;
        basalt::log::warn("basalt mistral5", "no room for prompt buffers and staging, reading in decode windows");
        windows = true;
        return true;
    };
    const auto most_off = [&] {
        int most = 0;
        for (int l = 0; l < NL; ++l) {
            int n = 0;
            for (int e = 0; e < NE; ++e) n += tier->locate(l, e).dev == nullptr;
            most = std::max(most, n);
        }
        return selective_ ? std::min(most, iq::kGroup) : most;
    };
    // Fast path: when >=2 direct peer GPUs have room for peer-side ring staging + compute, GPU 0 needs ZERO expert staging!
    bool all_mx4 = true;
    for (int l = 0; l < NL; ++l) {
        const ExpertLayer& el = m_.pack().experts[(size_t) l];
        if (el.gu_type != kTypeMxfp4 || el.d_type != kTypeMxfp4) { all_mx4 = false; break; }
    }
    bool try_peer_ram = false;
    int peer_min_ring = 3;
    if (!selective_ && all_mx4 && tier->peers().size() >= 2 && direct_.size() == tier->peers().size() &&
        std::all_of(direct_.begin(), direct_.end(), [](char d) { return d != 0; })) {
        // Candidate chunk sizes (preferring wider chunks that avoid a tiny 3rd pass on 16k while keeping >=3 ring slots on peers)
        const int cands[] = {want, 9216, 8192, 4096, 2048, 1024, 512};
        for (int min_r : {3, 2}) {
            for (int rtry : cands) {
                if (rtry > want || rtry < kMinChunk) continue;
                if (!can_peer_ram_pf(rtry, min_r)) continue;
                const uint64_t row_own = work_bytes(rtry) + kMargin;
                size_t fb = 0, tb = 0;
                if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) {
                    err = "cannot query free memory for peer-offload prompt path";
                    return false;
                }
                const uint64_t av = fb > tier->free_floor() ? fb - tier->free_floor() : 0;
                if (av >= row_own || (tier->partial_lend() && tier->lend(row_own))) {
                    tier->settle();
                    rows_ = fit_ = rtry;
                    try_peer_ram = true;
                    peer_min_ring = min_r;
                    break;
                }
            }
            if (try_peer_ram) break;
        }
    }
    // the room: the buffers, and two layers' staging of the experts off the card, which grows as the tier lends
    uint64_t own = work_bytes(rows_) + kMargin;
    int most = most_off();
    // the streams of the chunks beside the first one of a pass (a pass copies each layer's experts in once for all of them)
    const int chunks = most > 0 ? std::min(pass_limit(), (rows + rows_ - 1) / rows_) : 1;
    const uint64_t extra_per_row = (chunks - 1) * pass_row_bytes(g);
    uint64_t extra = rows_ * extra_per_row;
    slice_size_ = 0;
    bool fit_full = false;
    for (int round = 0; !try_peer_ram; ++round) {
        const uint64_t need = own + extra + 2 * (uint64_t) most * slot;   // above the tier's floor
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for the prompt path";
            return false;
        }
        const uint64_t avail = free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
        if (avail >= need) { fit_full = true; break; }
        // lending takes the deepest slots first, so the staging grows only once the layers with the fewest copies give
        // some up: each round asks for what the experts off the card need by then
        const uint64_t short_b = need - avail;
        const bool lent = round < 8 && tier->partial_lend() && tier->lend(need);
        if (!lent && extra > 0) {   // the extra chunks' streams are only worth the room the card can give for them
            extra = 0;
            round = -1;
            continue;
        }
        if (!lent && rows_ > kMinChunk) {
            rows_ = fit_ = std::max(kMinChunk, rows_ / 2);
            basalt::log::info("basalt mistral5", "prompt path: chunks of %d rows (the card is %llu MiB short for wider)", rows_,
                              (unsigned long long) (short_b >> 20));
            own = work_bytes(rows_) + kMargin;
            // Retry the shared expert pass at the new width. Its extra streams shrank too.
            extra = rows_ * extra_per_row;
            round = -1;
            continue;
        }
        if (!lent) {
            // Full 2-layer staging did not fit (e.g., 512x11.2 MiB Flash experts on a 24 GiB card).
            // Fall back to double-buffered sliced streaming staging, preferring wider chunks first.
            static constexpr int kSlices[] = {128, 64, 32, 16};
            bool fit_sliced = false;
            for (int rtry = want; !fit_sliced; rtry = std::max(kMinChunk, rtry / 2)) {
                const uint64_t row_own = work_bytes(rtry) + kMargin;
                for (int sl : kSlices) {
                    if (sl >= NE) continue;
                    const uint64_t sneed = row_own + 2 * (uint64_t) sl * slot;
                    size_t fb = 0, tb = 0;
                    if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) {
                        err = "cannot query free memory for sliced prompt path";
                        return false;
                    }
                    const uint64_t av = fb > tier->free_floor() ? fb - tier->free_floor() : 0;
                    if (av >= sneed || (tier->partial_lend() && tier->lend(sneed))) {
                        tier->settle();
                        most = most_off();
                        rows_ = fit_ = rtry;
                        own = row_own;
                        slice_size_ = sl;
                        fit_sliced = true;
                        break;
                    }
                }
                if (rtry == kMinChunk) break;
            }
            if (fit_sliced) break;
            basalt::log::warn("basalt mistral5", "prompt path: %llu MiB short after %d lends (%d experts a layer off the card)",
                              (unsigned long long) (short_b >> 20), round, most);
            return fallback();
        }
        tier->settle();
        most = most_off();
    }
    (void) fit_full;
    // The chunks keep the single-chunk row boundaries (each takes the rows one chunk after the other would), so a pass of
    // several reads the same numbers. Their streams were lent room above where the tier could give it; else the room left.
    int pass = 1;
    if (!selective_ && slice_size_ == 0 && !try_peer_ram && most > 0 && rows > rows_) {
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for prompt passes";
            return false;
        }
        const uint64_t need = tier->free_floor() + own + 2 * (uint64_t) most * slot;
        const uint64_t spare = free_b > need ? free_b - need : 0;
        pass = (int) std::min<uint64_t>({(uint64_t) kMaxPass, 1 + spare / (rows_ * pass_row_bytes(g)),
                                        (uint64_t) ((rows + rows_ - 1) / rows_)});
    }
    if (!m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) return false;
    cudaError_t status = alloc_all();
    stage_n_ = try_peer_ram ? 0 : (slice_size_ > 0 ? slice_size_ : most);
    if (status == cudaSuccess && stage_n_ > 0) {
        const size_t bytes = 2 * (size_t) stage_n_ * slot + 4096;   // zeroed past the last blob: the products read past it
        status = cudaMalloc((void**) &staging_, bytes);
        if (status == cudaSuccess) status = cudaMemsetAsync(staging_, 0, bytes, copy_);
    }
    if (status != cudaSuccess) {
        cudaGetLastError();
        if (status == cudaErrorMemoryAllocation) return fallback();
        free_all();
        err = std::string("cannot prepare the prompt buffers: ") + cudaGetErrorString(status);
        return false;
    }
    pass_streams_.assign(1, w_->streams);
    pass_io_.assign(1, w_->io);
    if (selective_) {
        if (most && tier->reads_open() &&
            cudaHostAlloc((void**) &file_buf_, 2 * (size_t) most * slot, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            file_buf_ = nullptr;   // mapped file fallback
        }
        began_ = true;
        return true;
    }
    for (int s = 1; s < pass; ++s) {
        bool ok = true;
        float* sb = (float*) core::device_take(bufs_, (size_t) rows_ * kStreams * g.n_embd * 4, ok);
        int32_t* io = ok ? (int32_t*) core::device_take(bufs_, (size_t) 2 * rows_ * 4, ok) : nullptr;
        if (!ok) {   // fewer chunks a pass: those that fit
            if (cudaGetLastError() == cudaErrorMemoryAllocation) break;
            free_all();
            err = "cannot allocate the prompt pass";
            return false;
        }
        pass_streams_.push_back(sb);
        pass_io_.push_back(io);
    }
    if (pass_cap() > 1)
        basalt::log::info("basalt mistral5", "prompt path: passes of %d chunks of %d rows (the experts off the card copied in once a "
                          "pass)", pass_cap(), rows_);
    ram_.assign((size_t) NL, {});
    slice_ram_.clear();
    std::vector<const void*> up((size_t) NL * NE, nullptr), dn((size_t) NL * NE, nullptr);
    std::vector<uint8_t> is_peer((size_t) NL * NE, 0);
    bool use_peer_pf = false;
    if (try_peer_ram) {
        if (!open_peer_ram_pf(rows_, peer_min_ring, up, dn, is_peer)) {
            free_all();
            err = "cannot open multi-peer RAM prefill buffers";
            return false;
        }
        use_peer_pf = true;
    } else if (!tier->peer_split().on()) {
        // Try opening resident-only peer-GPU prefill: peer cards compute their own resident experts in place.
        std::vector<const void*> peer_up((size_t) NL * NE, nullptr), peer_dn((size_t) NL * NE, nullptr);
        for (int l = 0; l < NL; ++l) {
            for (int e = 0; e < NE; ++e) {
                const core::ExpertTier::Source src = tier->locate(l, e);
                if (!src.dev && src.peer) {
                    peer_up[(size_t) l * NE + e] = src.peer;
                    peer_dn[(size_t) l * NE + e] = src.peer + m_.pack().experts[(size_t) l].layout.down_off;
                    is_peer[(size_t) l * NE + e] = 1;
                }
            }
        }
        use_peer_pf = all_mx4 && open_peer_pf(rows_, peer_up, peer_dn);
    }
    if (peer_ram_pf_on_) {
        basalt::log::info("basalt mistral5", "prompt path: 5-GPU chunk of %d rows (GPU 0 dense-only)", rows_);
    } else if (slice_size_ > 0) {
        const int ns = (NE + slice_size_ - 1) / slice_size_;
        slice_ram_.assign((size_t) NL * (size_t) ns, {});
        basalt::log::info("basalt mistral5",
                          "prompt path: sliced staging (%d experts/slice, %.0f MiB, %d slices/layer) with chunks of %d rows",
                          slice_size_, (double) (2 * (size_t) stage_n_ * slot) / 1048576.0, ns, rows_);
        for (int l = 0; l < NL; ++l) {
            for (int s = 0; s < ns; ++s) {
                const int gi = l * ns + s;
                const int b = gi & 1;
                const int e0 = s * slice_size_, e1 = std::min(NE, e0 + slice_size_);
                int k = 0, nb = 0;
                for (int e = e0; e < e1; ++e) {
                    const core::ExpertTier::Source src = tier->locate(l, e);
                    const uint8_t* dev = src.dev;
                    if (!dev) {
                        if (use_peer_pf && src.peer) continue;   // computed directly on peer card
                        dev = staging_ + ((size_t) b * stage_n_ + k) * slot;
                        Staged x{k++, tier->host_blob(l, e), m_.pack().experts[(size_t) l].blob_bytes};
                        x.batch = x.host && tier->pinned_blob(l, e) != nullptr;
                        if (!x.host) {
                            if (!src.peer || nb >= bounce_.n) {
                                free_all();
                                err = "expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place to copy from";
                                return false;
                            }
                            x.peer = src.peer, x.card = tier->home_card(l, e), x.bk = nb++;
                        }
                        slice_ram_[(size_t) gi].push_back(x);
                    }
                    up[(size_t) l * NE + e] = dev;
                    dn[(size_t) l * NE + e] = dev + m_.pack().experts[(size_t) l].layout.down_off;
                }
            }
        }
    } else {
        for (int l = 0; l < NL; ++l) {
            int k = 0, nb = 0;
            for (int e = 0; e < NE; ++e) {
                const core::ExpertTier::Source src = tier->locate(l, e);
                const uint8_t* dev = src.dev;
                if (!dev) {
                    if (use_peer_pf && src.peer) continue;   // computed directly on peer card
                    dev = staging_ + ((size_t) (l & 1) * stage_n_ + k) * slot;
                    Staged x{k++, tier->host_blob(l, e), m_.pack().experts[(size_t) l].blob_bytes};
                    x.batch = x.host && tier->pinned_blob(l, e) != nullptr;
                    if (!x.host) {   // a second card's home
                        if (!src.peer || nb >= bounce_.n) {
                            free_all();
                            err = "expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place to copy from";
                            return false;
                        }
                        x.peer = src.peer, x.card = tier->home_card(l, e), x.bk = nb++;
                    }
                    ram_[(size_t) l].push_back(x);
                }
                up[(size_t) l * NE + e] = dev;
                dn[(size_t) l * NE + e] = dev + m_.pack().experts[(size_t) l].layout.down_off;
            }
        }
    }
    cudaMemcpyAsync((void*) up_ptrs_, up.data(), up.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync((void*) dn_ptrs_, dn.data(), dn.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync((void*) is_peer_tab_, is_peer.data(), is_peer.size(), cudaMemcpyHostToDevice, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        free_all();
        err = "cannot write the prompt's expert tables";
        return false;
    }
    {
        int n_dev = 0, n_peer_skip = 0, n_pin = 0, n_page = 0, n_p2p = 0;
        const auto count_list = [&](const std::vector<Staged>& ls) {
            for (const Staged& x : ls) {
                if (x.host) { if (x.batch) ++n_pin; else ++n_page; }
                else ++n_p2p;
            }
        };
        if (peer_ram_pf_on_) {
            for (const PeerPrefill& pf : peer_pf_)
                for (const PeerSlice& ps : pf.slices) count_list(ps.list);
        } else if (slice_size_ > 0) for (const auto& ls : slice_ram_) count_list(ls);
        else for (const auto& ls : ram_) count_list(ls);
        for (int l = 0; l < NL; ++l)
            for (int e = 0; e < NE; ++e) {
                const auto src = tier->locate(l, e);
                if (src.dev) ++n_dev;
                else if (use_peer_pf && src.peer) ++n_peer_skip;
            }
        basalt::log::info("basalt mistral5",
                          "prompt staging stats: dev=%d peer_pf=%d ram_pinned=%d ram_pageable=%d p2p_copy=%d (blob=%.2f MiB, n_moe=%d)",
                          n_dev, n_peer_skip, n_pin, n_page, n_p2p,
                          (double) m_.pack().experts[0].blob_bytes / 1048576.0, NL);
    }
    began_ = true;
    return true;
}

bool PromptPath::end(cudaStream_t st, std::string& err) {
    if (!began_) return true;
    began_ = false;
    cudaStreamSynchronize(st);
    cudaStreamSynchronize(copy_);
    free_all();
    if (used_) {
        basalt::log::info("basalt mistral5", "prompt experts: %lld used, %lld copied, %lld from file",
                          (long long) used_, (long long) transfers_, (long long) file_count_);
        used_ = transfers_ = file_count_ = 0;
    }
    return restore_tier(st, err);
}

uint64_t PromptPath::held_bytes() const {
    if (!began_) return 0;
    return work_bytes(rows_) + (staging_ ? 2 * (uint64_t) stage_n_ * m_.stage_slot() + 4096 : 0);
}

bool PromptPath::restore_tier(cudaStream_t st, std::string& err) {
    core::ExpertTier* tier = m_.tier();
    // Only a capacity shortfall can leave the copies lent. Decode windows can still read the experts from RAM.
    bool no_room = false;
    if (!tier->reclaim(err, true, &no_room)) {
        if (!no_room) return false;
        basalt::log::warn("basalt mistral5", "the caches kept part of the expert copies: %s", err.c_str());
        err.clear();
    }
    tier->grow();
    if (!m_.experts()->prompt_begin(st, err)) return false;
    if (cudaStreamSynchronize(st) == cudaSuccess) return true;
    err = "cannot restore the expert tables after the prompt";
    return false;
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens ? tokens[i] : 0;
        io_h_[kMaxChunk + i] = (int32_t) (pos0 + i);
    }
    Work& w = *w_;
    cudaMemcpyAsync(w.io, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(w.io + w.R, io_h_ + kMaxChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
}

void PromptPath::issue_list(const std::vector<Staged>& list, int b) {
    const uint64_t slot = m_.stage_slot();
    cudaStreamWaitEvent(copy_, done_[b], 0);
    // a layer's second-card homes are on one card, or on each of them with split homes; where a card reaches the main card its homes
    // go card to card (below)
    const size_t n_cards = m_.tier()->peers().size();
    std::vector<char> on_card(n_cards, 0);
    for (const Staged& x : list)
        if (!x.host) on_card[(size_t) x.card] = 1;
    const auto direct_of = [&](size_t card) { return !direct_.empty() && direct_[card]; };
    // otherwise a second card's homes go out to the bounce first, on its own link, once the copies in of this half before have landed
    for (size_t card = 0; card < n_cards; ++card) {
        if (!on_card[card] || direct_of(card)) continue;
        cudaSetDevice(m_.tier()->peers()[card]->device());
        cudaStreamWaitEvent(bounce_.st[card], copied_[b], 0);
        for (const Staged& x : list) {
            if (x.host || x.card != (int) card) continue;
            batch_dst_.push_back(bounce_slot(b, x.bk));
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToHost, bounce_.st[card]);
        cudaEventRecord(bounce_.out[card * 2 + b], bounce_.st[card]);
        cudaSetDevice(m_.device());
    }
    for (const Staged& x : list) {
        if (!x.host) continue;
        uint8_t* to = staging_ + ((size_t) b * stage_n_ + x.k) * slot;
        if (x.batch) {
            batch_dst_.push_back(to);
            batch_src_.push_back(x.host);
            batch_len_.push_back(x.bytes);
        } else {
            cudaMemcpyAsync(to, x.host, x.bytes, cudaMemcpyHostToDevice, copy_);
        }
    }
    flush_copies(cudaMemcpyHostToDevice, copy_);   // before the wait below: they run while the second card's leg out is on its link
    for (size_t card = 0; card < n_cards; ++card) {
        if (!on_card[card]) continue;
        if (direct_of(card)) {   // one hop: the second card's memory into the staging, on the main card's copy stream
            for (const Staged& x : list) {
                if (x.host || x.card != (int) card) continue;
                batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
                batch_src_.push_back(x.peer);
                batch_len_.push_back(x.bytes);
            }
            flush_copies(cudaMemcpyDeviceToDevice, copy_);
        } else {
            cudaStreamWaitEvent(copy_, bounce_.out[card * 2 + b], 0);
            for (const Staged& x : list) {
                if (x.host || x.card != (int) card) continue;
                batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
                batch_src_.push_back(bounce_slot(b, x.bk));
                batch_len_.push_back(x.bytes);
            }
            flush_copies(cudaMemcpyHostToDevice, copy_);
        }
    }
    cudaEventRecord(copied_[b], copy_);
}

void PromptPath::issue(int l) { issue_list(ram_[(size_t) l], l & 1); }
void PromptPath::issue_slice(int gi) { issue_list(slice_ram_[(size_t) gi], gi & 1); }

// The listed copies on `st` as one batched call: one call for a layer's hundreds of experts costs the host far less than a call
// each, which leaves the launches of the kernels behind it waiting. Where the runtime has no batched copy, or refuses the list,
// they go one by one, and so from then on in that direction. The bytes and where they land are the same either way.
void PromptPath::flush_copies(cudaMemcpyKind kind, cudaStream_t st) {
    if (batch_dst_.empty()) return;
    bool& ok = batch_ok_[kind == cudaMemcpyDeviceToHost ? 0 : kind == cudaMemcpyHostToDevice ? 1 : 2];
    if (!(ok && core::memcpy_batch_async(batch_dst_, batch_src_, batch_len_, st))) {
        ok = false;
        for (size_t i = 0; i < batch_dst_.size(); ++i) cudaMemcpyAsync(batch_dst_[i], batch_src_[i], batch_len_[i], kind, st);
    }
    batch_dst_.clear();
    batch_src_.clear();
    batch_len_.clear();
}

void PromptPath::start(cudaStream_t st) {
    if (selective_) return;
    if (peer_ram_pf_on_) {
        for (size_t c = 0; c < peer_pf_.size(); ++c) {
            PeerPrefill& pf = peer_pf_[c];
            cudaSetDevice(pf.device);
            for (int sl = 0; sl < pf.ring_n; ++sl) cudaEventRecord(pf.done_slot[sl], pf.st);
            const int n0 = std::min(pf.ring_n, (int) pf.slices.size());
            for (int gi = 0; gi < n0; ++gi) issue_peer_slice((int) c, gi);
        }
        cudaSetDevice(m_.device());
    }
    if (!staging_) return;
    cudaEventRecord(done_[0], st);   // the chunk before's last reads of the staging come first
    cudaEventRecord(done_[1], st);
    if (slice_size_ > 0) {
        const int total = (int) slice_ram_.size();
        for (int gi = 0; gi < std::min(2, total); ++gi) issue_slice(gi);
    } else {
        for (int l = 0; l < std::min(2, m_.geo().n_moe); ++l) issue(l);
    }
}

// The one-matrix plan of a chunk's `rows` rows (bounds {0, rows} and its GEMM blocks), written when the rows change.
void PromptPath::plan_rows(int rows, cudaStream_t st) {
    if (rows == plan_rows_) return;
    const int32_t b[2] = {0, rows};
    cudaMemcpyAsync(bounds1_, b, 8, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
    mx::plan_blocks(bounds1_, 1, blk1_, st);
    plan_rows_ = rows;
}

mx::Product PromptPath::one(const Mx8& m, const void* act, int rows) const {
    mx::Product p;
    p.base = m.w;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.n = 1;
    p.act = act;
    p.act_rows = rows;
    p.bounds = bounds1_;
    p.blk_off = blk1_;
    p.blocks = mx::max_blocks(rows, 1);
    return p;
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
    plan_rows(rows, st);
    mx::quantize_tokens(x, rows, m.K, m.K, xq_, st);
    mx::Product p = one(m, xq_, rows);
    p.dst = y;
    p.ld_dst = m.rows;
    mx::run(p, st);
}

void PromptPath::mlp(const Mx8& up, const Mx8& down, const float* x, int rows, float* y, cudaStream_t st) {
    plan_rows(rows, st);
    mx::quantize_tokens(x, rows, up.K, up.K, xq_, st);
    mx::Product u = one(up, xq_, rows);
    u.relu2_act = eb_.xq_h;   // H [rows][up.rows] in MXFP8 planes straight from the product
    u.relu2_rows = rows;
    u.relu2_cap = m_.geo().clamp;
    mx::run(u, st);
    mx::Product d = one(down, eb_.xq_h, rows);
    d.dst = y;
    d.ld_dst = down.rows;
    mx::run(d, st);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    bk::f32_to_bf16_bulk(x, xb_, (int64_t) rows * K, st);
    gemm_xb(w, n_out, K, rows, y, ld_y, false, st);
}

// y [rows][ld_y] (+)= xb_ [rows][K] . w^T on the BF16 tensor cores, FP32 accumulation.
void PromptPath::gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, int rows, float* y, int64_t ld_y, bool accumulate,
                         cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          xb_, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::route(const float* x, int rows, const uint16_t* router, const float* bias, const bk::RouterArgs& ra,
                       const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw, float* lat, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd, n = (int64_t) rows * E;
    bk::f32_to_bf16_bulk(x, xb_, n, st);
    gemm_xb(lat_down, g.n_latent, E, rows, lat, g.n_latent, false, st);
    gemm_xb(router, g.n_expert, E, rows, rlog, g.n_expert, false, st);
    bf16_lo(x, xb_, n, st);
    gemm_xb(router, g.n_expert, E, rows, rlog, g.n_expert, true, st);
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
}

size_t ExpertBufs::hidden_bytes(const Geometry& g, int rows) {
    return std::max(mx::act_bytes((int64_t) rows * g.n_used, g.n_ff_exp), mx::act_bytes(rows, g.n_ff));
}

void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st) {
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp;
    bk::moe_sort(ids, rows, g.n_used, NE, b.sort_scr, b.bounds, b.tok, b.dst, nullptr, st);
    mx::plan_blocks(b.bounds, NE, b.blk, st);
    mx::Product up;   // W4A8: the experts' MXFP4 codes widened to E4M3 on the FP8 block-scaled MMA
    up.blobs = up_blobs;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = NE;
    up.act = xq_lat;
    up.act_rows = lat_rows;
    up.bounds = b.bounds;
    up.blk_off = b.blk;
    up.blocks = mx::max_blocks(max_pairs, NE);
    up.ids = b.tok;
    up.w_mxfp4 = true;
    up.relu2_act = b.xq_h;   // the squared ReLU rounded to MXFP8 in the product's epilogue: H never lands in FP32
    up.relu2_rows = max_pairs;
    up.relu2_cap = g.clamp;
    mx::run(up, st);
    mx::Product dn = up;
    dn.relu2_act = nullptr;
    dn.blobs = dn_blobs;
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.act = b.xq_h;
    dn.act_rows = max_pairs;
    dn.ids = nullptr;
    dn.dst_ids = b.dst;
    dn.dst = out;
    dn.ld_dst = LT;
    mx::run(dn, st);
}

void PromptPath::join_peer(int l, cudaStream_t st) {
    if (peer_ram_pf_on_) {
        for (const PeerPrefill& pf : peer_pf_)
            if (pf.done) cudaStreamWaitEvent(st, pf.done, 0);
        return;
    }
    if (!peer_pf_on_) return;
    const int pc = m_.tier()->peer_card_index(l);
    if (pc >= 0 && (size_t) pc < peer_pf_.size()) cudaStreamWaitEvent(st, peer_pf_[(size_t) pc].done, 0);
}

void PromptPath::experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    if (selective_) return iq_experts(l, lat, ids, rows, out, st);
    const ExpertLayer& layer = m_.pack().experts[(size_t) l];
    const int NE = g.n_expert, LT = g.n_latent;
    const bool mx4 = layer.gu_type == kTypeMxfp4 && layer.d_type == kTypeMxfp4;
    if (!mx4) {
        const auto* up = reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE);
        if (staging_) cudaStreamWaitEvent(st, copied_[l & 1], 0);
        for (int r = 0; r < rows; r += kRows)
            grouped_experts(*w_, g, layer, up, lat + (size_t) r * LT, ids + (size_t) r * g.n_used,
                            std::min(kRows, rows - r), out + (size_t) r * g.n_used * LT, st);
        if (staging_ && !hold_) {
            cudaEventRecord(done_[l & 1], st);
            if (l + 2 < g.n_moe) issue(l + 2);
        }
        return;
    }
    mx::quantize_tokens(lat, rows, LT, LT, xq_lat_, st);
    if (peer_ram_pf_on_) {
        const int pairs = rows * g.n_used;
        const int np = (int) peer_pf_.size();
        PeerIdOut pout{};
        pout.main_ids = ids_main_;
        for (int c = 0; c < np; ++c) pout.peer_ids[c] = ids_peers_[c];
        split_owner_ids(ids, is_peer_tab_ + (size_t) l * NE, pairs, np, pout, st);
        cudaEventRecord(lat_ready_, st);
        const int pc = m_.tier()->peer_card_index(l);
        const bool split_on = m_.tier()->peer_split().on();
        const int F = g.n_ff_exp;
        for (int c = 0; c < np; ++c) {
            PeerPrefill& pf = peer_pf_[(size_t) c];
            const int gi0 = pf.layer_slice_beg[(size_t) l];
            const int gi1 = pf.layer_slice_end[(size_t) l];
            const bool is_res = (gi0 >= gi1) && (split_on || c == pc);
            if (!is_res && gi0 >= gi1) continue;
            cudaSetDevice(pf.device);
            cudaStreamWaitEvent(pf.st, lat_ready_, 0);
            cudaMemcpyPeerAsync(pf.xq_lat, pf.device, xq_lat_, m_.device(), mx::act_bytes(rows, LT), pf.st);
            cudaMemcpyPeerAsync(pf.ids, pf.device, ids_peers_[c], m_.device(), (size_t) pairs * sizeof(int32_t), pf.st);
            if (is_res) {
                expert_products(g, pf.eb,
                                reinterpret_cast<const unsigned long long*>(pf.up_ptrs + (size_t) l * NE),
                                reinterpret_cast<const unsigned long long*>(pf.dn_ptrs + (size_t) l * NE),
                                pf.xq_lat, rows, pf.ids, rows, (int64_t) pairs, out, pf.st);
            } else {
                const auto* up_base = reinterpret_cast<const unsigned long long*>(pf.up_ptrs + (size_t) l * NE);
                const auto* dn_base = reinterpret_cast<const unsigned long long*>(pf.dn_ptrs + (size_t) l * NE);
                bk::moe_sort(pf.ids, rows, g.n_used, NE, pf.eb.sort_scr, pf.eb.bounds, pf.eb.tok, pf.eb.dst, nullptr, pf.st);
                const int total_sl = (int) pf.slices.size();
                for (int gi = gi0; gi < gi1; ++gi) {
                    const PeerSlice& ps = pf.slices[(size_t) gi];
                    const int sl = gi % pf.ring_n;
                    cudaStreamWaitEvent(pf.st, pf.copied[sl], 0);
                    mx::plan_blocks(pf.eb.bounds + ps.e0, ps.cnt, pf.eb.blk, pf.st);
                    mx::Product up;
                    up.blobs = up_base + ps.e0;
                    up.w_rows = F;
                    up.w_cols = LT;
                    up.n = ps.cnt;
                    up.act = pf.xq_lat;
                    up.act_rows = rows;
                    up.bounds = pf.eb.bounds + ps.e0;
                    up.blk_off = pf.eb.blk;
                    up.blocks = mx::max_blocks(pairs, ps.cnt);
                    up.ids = pf.eb.tok;
                    up.w_mxfp4 = true;
                    up.relu2_act = pf.eb.xq_h;
                    up.relu2_rows = pairs;
                    up.relu2_cap = g.clamp;
                    mx::run(up, pf.st);
                    mx::Product dn = up;
                    dn.relu2_act = nullptr;
                    dn.blobs = dn_base + ps.e0;
                    dn.w_rows = LT;
                    dn.w_cols = F;
                    dn.act = pf.eb.xq_h;
                    dn.act_rows = pairs;
                    dn.ids = nullptr;
                    dn.dst_ids = pf.eb.dst;
                    dn.dst = out;
                    dn.ld_dst = LT;
                    mx::run(dn, pf.st);
                    cudaEventRecord(pf.done_slot[sl], pf.st);
                    if (gi + pf.ring_n < total_sl) {
                        issue_peer_slice(c, gi + pf.ring_n);
                        cudaSetDevice(pf.device);
                    }
                }
            }
            cudaEventRecord(pf.done, pf.st);
        }
        cudaSetDevice(m_.device());
        if (main_dev_cnt_[(size_t) l] > 0) {
            expert_products(g, eb_,
                            reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE),
                            reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE),
                            xq_lat_, rows, ids_main_, rows, (int64_t) pairs, out, st);
        }
        return;
    }
    const int32_t* main_ids = ids;
    if (peer_pf_on_) {
        const int pc = m_.tier()->peer_card_index(l);
        if (pc >= 0 && (size_t) pc < peer_pf_.size()) {
            const int pairs = rows * g.n_used;
            split_peer_ids(ids, is_peer_tab_ + (size_t) l * NE, pairs, ids_main_, ids_peer_, st);
            cudaEventRecord(lat_ready_, st);
            PeerPrefill& pf = peer_pf_[(size_t) pc];
            cudaSetDevice(pf.device);
            cudaStreamWaitEvent(pf.st, lat_ready_, 0);
            cudaMemcpyPeerAsync(pf.xq_lat, pf.device, xq_lat_, m_.device(), mx::act_bytes(rows, LT), pf.st);
            cudaMemcpyPeerAsync(pf.ids, pf.device, ids_peer_, m_.device(), (size_t) pairs * sizeof(int32_t), pf.st);
            expert_products(g, pf.eb, reinterpret_cast<const unsigned long long*>(pf.up_ptrs + (size_t) l * NE),
                            reinterpret_cast<const unsigned long long*>(pf.dn_ptrs + (size_t) l * NE), pf.xq_lat, rows,
                            pf.ids, rows, (int64_t) pairs, out, pf.st);
            cudaEventRecord(pf.done, pf.st);
            cudaSetDevice(m_.device());
            main_ids = ids_main_;
        }
    }
    if (slice_size_ > 0) {
        const int F = g.n_ff_exp;
        const int64_t max_pairs = (int64_t) rows * g.n_used;
        const int ns = (NE + slice_size_ - 1) / slice_size_;
        const int total = (int) slice_ram_.size();
        const auto* up_base = reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE);
        const auto* dn_base = reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE);
        bk::moe_sort(main_ids, rows, g.n_used, NE, eb_.sort_scr, eb_.bounds, eb_.tok, eb_.dst, nullptr, st);
        for (int s = 0; s < ns; ++s) {
            const int gi = l * ns + s;
            const int b = gi & 1;
            const int e0 = s * slice_size_;
            const int cnt = std::min(slice_size_, NE - e0);
            cudaStreamWaitEvent(st, copied_[b], 0);
            mx::plan_blocks(eb_.bounds + e0, cnt, eb_.blk, st);
            mx::Product up;
            up.blobs = up_base + e0;
            up.w_rows = F;
            up.w_cols = LT;
            up.n = cnt;
            up.act = xq_lat_;
            up.act_rows = rows;
            up.bounds = eb_.bounds + e0;
            up.blk_off = eb_.blk;
            up.blocks = mx::max_blocks(max_pairs, cnt);
            up.ids = eb_.tok;
            up.w_mxfp4 = true;
            up.relu2_act = eb_.xq_h;
            up.relu2_rows = max_pairs;
            up.relu2_cap = g.clamp;
            mx::run(up, st);
            mx::Product dn = up;
            dn.relu2_act = nullptr;
            dn.blobs = dn_base + e0;
            dn.w_rows = LT;
            dn.w_cols = F;
            dn.act = eb_.xq_h;
            dn.act_rows = max_pairs;
            dn.ids = nullptr;
            dn.dst_ids = eb_.dst;
            dn.dst = out;
            dn.ld_dst = LT;
            mx::run(dn, st);
            cudaEventRecord(done_[b], st);
            if (gi + 2 < total) issue_slice(gi + 2);
        }
        return;
    }
    if (staging_) cudaStreamWaitEvent(st, copied_[l & 1], 0);
    expert_products(g, eb_, reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE),
                    reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), xq_lat_, rows, main_ids, rows,
                    (int64_t) rows * g.n_used, out, st);
    if (staging_ && !hold_) {   // only the last chunk releases the layer's staging
        cudaEventRecord(done_[l & 1], st);
        if (l + 2 < g.n_moe) issue(l + 2);
    }
}

}  // namespace basalt::models::mistral5
