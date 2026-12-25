// src/models/deepseek41/tp_attn.cpp - multi-GPU tensor-parallel dense attention lifecycle, sharded weight loading,
// CUDA-graphed decode peer dispatch, and tiled MMQ prefill.
#include "models/deepseek41/tp_attn.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/deepseek41/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>

namespace basalt::models::deepseek41 {
namespace {

constexpr int kMxfp8Type = 46;
constexpr int kMxfp8SuperElems = 128;
constexpr size_t kMxfp8SuperBytes = 132;

constexpr size_t kQbFullBytes =
    (size_t) (kAttnHeads * kAttnHeadDim) * (kAttnQRank / kMxfp8SuperElems) * kMxfp8SuperBytes;     // 43,253,760
constexpr size_t kOaFullBytes =
    (size_t) (kAttnGroups * kAttnOutRank) * (kAttnGroupIn / kMxfp8SuperElems) * kMxfp8SuperBytes;  // 34,603,008
constexpr size_t kObRowBytes =
    (size_t) ((kAttnGroups * kAttnOutRank) / kMxfp8SuperElems) * kMxfp8SuperBytes;                 // 8,448
constexpr size_t kObFullBytes = (size_t) kAttnEmbd * kObRowBytes;                                  // 43,253,760

bool enable_p2p_pair(int a, int b) {
    int ab = 0, ba = 0;
    if (cudaDeviceCanAccessPeer(&ab, a, b) != cudaSuccess || !ab) return false;
    if (cudaDeviceCanAccessPeer(&ba, b, a) != cudaSuccess || !ba) return false;
    {
        core::OnDevice here(a);
        const cudaError_t e = cudaDeviceEnablePeerAccess(b, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
            (void) cudaGetLastError();
            return false;
        }
        (void) cudaGetLastError();
    }
    {
        core::OnDevice here(b);
        const cudaError_t e = cudaDeviceEnablePeerAccess(a, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
            (void) cudaGetLastError();
            return false;
        }
        (void) cudaGetLastError();
    }
    return true;
}

}  // namespace

TpAttn::TpAttn() = default;

TpAttn::~TpAttn() {
    close_prefill();
    if (tp_n_ > 1) {
        abort_and_sync();
    }
    for (int r = 1; r < tp_n_; ++r) {
        core::OnDevice here(devs_[(size_t) r]);
        for (PeerGraphEntry& e : peer_graphs_[(size_t) r]) {
            if (e.exec) cudaGraphExecDestroy(e.exec);
        }
        peer_graphs_[(size_t) r].clear();
        for (PeerGraphEntry& e : peer_win_graphs_[(size_t) r]) {
            if (e.exec) cudaGraphExecDestroy(e.exec);
        }
        peer_win_graphs_[(size_t) r].clear();
        if (peer_ev_done_[(size_t) r]) cudaEventDestroy(peer_ev_done_[(size_t) r]);
        if (peer_stream_[(size_t) r]) cudaStreamDestroy(peer_stream_[(size_t) r]);
        for (void* p : peer_allocs_[(size_t) r]) cudaFree(p);
        peer_allocs_[(size_t) r].clear();
    }
    if (!devs_.empty()) {
        core::OnDevice here(devs_[0]);
        if (ev_go_) cudaEventDestroy(ev_go_);
        for (void* p : rank0_scratch_) cudaFree(p);
        for (void* p : owned_rank0_) cudaFree(p);
    }
    if (h_abort_) cudaFreeHost(h_abort_);
}

bool TpAttn::is_sharded_tensor(const std::string& name) {
    if (name.rfind("blk.", 0) != 0) return false;
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos) return false;
    const std::string suf = name.substr(dot + 1);
    return suf == "attn_q_b.weight" || suf == "attn_output_a.weight" || suf == "attn_output_b.weight";
}

int TpAttn::want_tp(const model::GpuCards& gpus, const Pack& pack, int cut, std::vector<int>& devs_out) {
    devs_out.clear();
    if (cut > 0 || gpus.diag_same || gpus.mode != program::GpuMode::Peer || gpus.cards.size() < 2) return 1;
    int req_tp = 0;
    if (const char* env = std::getenv("BASALT_DS41_TP_ATTN")) {
        if (env[0] == '0' || env[0] == '1') return 1;
        req_tp = std::atoi(env);
        if (req_tp != 2 && req_tp != 4) return 1;
    }
    const int n_cards = (int) gpus.cards.size();
    int want = req_tp > 0 ? req_tp : (n_cards >= 4 ? 4 : 2);
    if (want == 4 && n_cards < 4) want = req_tp == 4 ? 1 : 2;
    if (want < 2 || n_cards < want) return 1;

    // Verify all layers have MXFP8 attn_q_b, attn_output_a, attn_output_b with exact expected byte sizes.
    const int nl = pack.geo.n_layers;
    if (nl <= 0) return 1;
    for (int il = 0; il < nl; ++il) {
        const std::string pfx = "blk." + std::to_string(il) + ".";
        const TensorRef* qb = pack.find(pfx + "attn_q_b.weight");
        const TensorRef* oa = pack.find(pfx + "attn_output_a.weight");
        const TensorRef* ob = pack.find(pfx + "attn_output_b.weight");
        if (!qb || !oa || !ob) return 1;
        if (qb->type != kMxfp8Type || oa->type != kMxfp8Type || ob->type != kMxfp8Type) return 1;
        if (qb->bytes != kQbFullBytes || oa->bytes != kOaFullBytes || ob->bytes != kObFullBytes) return 1;
    }

    // Check distinct devices and bidirectional P2P capability against rank 0.
    const int dev0 = gpus.cards[0].device;
    std::vector<int> devs;
    devs.push_back(dev0);
    for (int c = 1; c < n_cards && (int) devs.size() < want; ++c) {
        const int d = gpus.cards[(size_t) c].device;
        if (std::find(devs.begin(), devs.end(), d) != devs.end()) continue;
        int ab = 0, ba = 0;
        if (cudaDeviceCanAccessPeer(&ab, dev0, d) != cudaSuccess || !ab) continue;
        if (cudaDeviceCanAccessPeer(&ba, d, dev0) != cudaSuccess || !ba) continue;
        devs.push_back(d);
    }
    if ((int) devs.size() < want) {
        if (req_tp == 0 && want == 4 && devs.size() >= 2) {
            devs.resize(2);
            want = 2;
        } else {
            return 1;
        }
    }
    devs_out = std::move(devs);
    return want;
}

bool TpAttn::init_common(const std::vector<int>& devs, int n_layers, int max_rows, std::string& err) {
    if ((devs.size() != 2 && devs.size() != 4) || n_layers <= 0 || max_rows < 1 || max_rows > kAttnMaxRows) {
        err = "tp_attn: invalid configuration";
        return false;
    }
    tp_n_ = (int) devs.size();
    n_peers_ = tp_n_ - 1;
    n_layers_ = n_layers;
    max_rows_ = max_rows;
    heads_per_rank_ = kAttnHeads / tp_n_;
    groups_per_rank_ = kAttnGroups / tp_n_;
    peer_mask_ = (1u << n_peers_) - 1u;
    devs_ = devs;

    for (int r = 1; r < tp_n_; ++r) {
        if (!enable_p2p_pair(devs_[0], devs_[(size_t) r])) {
            err = "tp_attn: cannot enable bidirectional P2P between GPU " + std::to_string(devs_[0]) + " and GPU " +
                  std::to_string(devs_[(size_t) r]);
            return false;
        }
    }

    // Mapped pinned abort flag visible across all participating devices.
    if (cudaHostAlloc((void**) &h_abort_, 64, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
        err = "tp_attn: cannot allocate pinned abort flag";
        return false;
    }
    *h_abort_ = 0u;
    for (int r = 0; r < tp_n_; ++r) {
        core::OnDevice here(devs_[(size_t) r]);
        if (cudaHostGetDevicePointer((void**) &d_abort_[(size_t) r], h_abort_, 0) != cudaSuccess) {
            err = "tp_attn: cannot map abort flag on GPU " + std::to_string(devs_[(size_t) r]);
            return false;
        }
    }

    // Rank 0 decode scratch & control block.
    {
        core::OnDevice here(devs_[0]);
        auto alloc0 = [&](void** p, size_t bytes) -> bool {
            void* v = nullptr;
            if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
            cudaMemset(v, 0, bytes);
            rank0_scratch_.push_back(v);
            *p = v;
            return true;
        };
        const size_t q_loc_b = (size_t) max_rows_ * (size_t) heads_per_rank_ * kAttnHeadDim * sizeof(float);
        const size_t attn_q8_b = (size_t) max_rows_ * (size_t) groups_per_rank_ * kernels::native_q8_1_bytes(kAttnGroupIn, 1);
        const size_t oa_b = (size_t) max_rows_ * (size_t) groups_per_rank_ * kAttnOutRank * sizeof(float);
        const size_t oa_q8_b = kernels::native_q8_1_bytes(groups_per_rank_ * kAttnOutRank, max_rows_);
        const size_t out_part_b = (((size_t) max_rows_ * kAttnEmbd * sizeof(float)) + 255) & ~(size_t) 255;
        void* out_all = nullptr;
        if (!alloc0((void**) &d_q_local0_, q_loc_b) || !alloc0(&d_attn_q8_0_, attn_q8_b) ||
            !alloc0((void**) &d_oa_0_, oa_b) || !alloc0(&d_oa_q8_0_, oa_q8_b) ||
            !alloc0(&out_all, (size_t) tp_n_ * out_part_b) || !alloc0((void**) &d_ctrl0_, 256) ||
            cudaEventCreateWithFlags(&ev_go_, cudaEventDisableTiming) != cudaSuccess) {
            err = "tp_attn: out of device memory on primary GPU " + std::to_string(devs_[0]);
            return false;
        }
        for (int r = 0; r < tp_n_; ++r) {
            d_out_partial_[(size_t) r] = reinterpret_cast<float*>(static_cast<uint8_t*>(out_all) + (size_t) r * out_part_b);
        }
    }

    // Peer decode streams, events, scratch & control blocks.
    for (int r = 1; r < tp_n_; ++r) {
        core::OnDevice here(devs_[(size_t) r]);
        int least = 0, greatest = 0;
        cudaDeviceGetStreamPriorityRange(&least, &greatest);
        if (cudaStreamCreateWithPriority(&peer_stream_[(size_t) r], cudaStreamNonBlocking, greatest) != cudaSuccess ||
            cudaEventCreateWithFlags(&peer_ev_done_[(size_t) r], cudaEventDisableTiming) != cudaSuccess) {
            err = "tp_attn: cannot create peer stream/event on GPU " + std::to_string(devs_[(size_t) r]);
            return false;
        }
        auto allocp = [&](void** p, size_t bytes) -> bool {
            void* v = nullptr;
            if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
            cudaMemset(v, 0, bytes);
            peer_allocs_[(size_t) r].push_back(v);
            *p = v;
            return true;
        };
        const size_t qr_q8_b = kernels::native_q8_1_bytes(kAttnQRank, max_rows_);
        const size_t qpos_b = ((size_t) max_rows_ * sizeof(int32_t) + 255) & ~(size_t) 255;
        const size_t q_loc_b = (size_t) max_rows_ * (size_t) heads_per_rank_ * kAttnHeadDim * sizeof(float);
        const size_t attn_q8_b = (size_t) max_rows_ * (size_t) groups_per_rank_ * kernels::native_q8_1_bytes(kAttnGroupIn, 1);
        const size_t oa_b = (size_t) max_rows_ * (size_t) groups_per_rank_ * kAttnOutRank * sizeof(float);
        const size_t oa_q8_b = kernels::native_q8_1_bytes(groups_per_rank_ * kAttnOutRank, max_rows_);
        const size_t out_b = (size_t) max_rows_ * kAttnEmbd * sizeof(float);
        if (!allocp(&peer_d_qr_q8_[(size_t) r], qr_q8_b) || !allocp((void**) &peer_d_qpos_[(size_t) r], qpos_b) ||
            !allocp((void**) &peer_d_q_local_[(size_t) r], q_loc_b) || !allocp(&peer_d_attn_q8_[(size_t) r], attn_q8_b) ||
            !allocp((void**) &peer_d_oa_[(size_t) r], oa_b) || !allocp(&peer_d_oa_q8_[(size_t) r], oa_q8_b) ||
            !allocp((void**) &peer_d_out_local_[(size_t) r], out_b) || !allocp((void**) &peer_d_ctrl_[(size_t) r], 256)) {
            err = "tp_attn: out of device memory on peer GPU " + std::to_string(devs_[(size_t) r]);
            return false;
        }
        peer_graphs_[(size_t) r].resize((size_t) n_layers_ * (size_t) (max_rows_ + 1));
        peer_win_graphs_[(size_t) r].resize((size_t) (max_rows_ + 1));
    }
    single_r_tick_.assign((size_t) (max_rows_ + 1), 0);

    for (int r = 0; r < tp_n_; ++r) {
        qb_[(size_t) r].assign((size_t) n_layers_, nullptr);
        oa_[(size_t) r].assign((size_t) n_layers_, nullptr);
        ob_[(size_t) r].assign((size_t) n_layers_, nullptr);
    }
    return true;
}

bool TpAttn::init(const Pack& pack, int embd_fd, const std::vector<int>& devs, int max_rows, core::LoadPlan& plan,
                  std::map<std::string, DevTensor>& dev, std::string& err) {
    const int nl = pack.geo.n_layers;
    if (!init_common(devs, nl, max_rows, err)) return false;

    const size_t qb_shard = kQbFullBytes / (size_t) tp_n_;
    const size_t oa_shard = kOaFullBytes / (size_t) tp_n_;
    const size_t ob_row_shard = kObRowBytes / (size_t) tp_n_;
    const size_t ob_shard = kObFullBytes / (size_t) tp_n_;
    const int dense_file = plan.file_fd(embd_fd);

    std::vector<uint64_t> ob_offsets((size_t) nl, 0);
    for (int il = 0; il < nl; ++il) {
        const std::string pfx = "blk." + std::to_string(il) + ".";
        const std::string qb_name = pfx + "attn_q_b.weight";
        const std::string oa_name = pfx + "attn_output_a.weight";
        const std::string ob_name = pfx + "attn_output_b.weight";
        const TensorRef* qb_t = pack.find(qb_name);
        const TensorRef* oa_t = pack.find(oa_name);
        const TensorRef* ob_t = pack.find(ob_name);
        if (!qb_t || !oa_t || !ob_t) {
            err = "tp_attn: missing dense attention tensors at layer " + std::to_string(il);
            return false;
        }
        ob_offsets[(size_t) il] = ob_t->offset;

        auto alloc_and_reg = [&](const std::string& name, const TensorRef& ref, size_t shard_b,
                                 std::array<std::vector<void*>, kMaxTp>& table, bool queue_read) -> bool {
            for (int r = 0; r < tp_n_; ++r) {
                core::OnDevice here(devs_[(size_t) r]);
                void* p = nullptr;
                if (cudaMalloc(&p, shard_b) != cudaSuccess) {
                    err = "tp_attn: out of device memory allocating " + name + " shard " + std::to_string(r) +
                          " on GPU " + std::to_string(devs_[(size_t) r]);
                    return false;
                }
                table[(size_t) r][(size_t) il] = p;
                if (r == 0) {
                    DevTensor d;
                    d.ptr = p;
                    d.type = ref.type;
                    d.bytes = shard_b;
                    d.device = devs_[0];
                    d.shape = ref.shape;
                    dev.emplace(name, std::move(d));
                } else {
                    peer_allocs_[(size_t) r].push_back(p);
                }
                if (queue_read) {
                    core::LoadItem it;
                    it.file = dense_file;
                    it.off = ref.offset + (uint64_t) r * shard_b;
                    it.bytes = shard_b;
                    it.dev = p;
                    it.device = devs_[(size_t) r];
                    it.conv = core::Conv::Copy;
                    plan.add(it);
                }
            }
            return true;
        };

        if (!alloc_and_reg(qb_name, *qb_t, qb_shard, qb_, true) ||
            !alloc_and_reg(oa_name, *oa_t, oa_shard, oa_, true) ||
            !alloc_and_reg(ob_name, *ob_t, ob_shard, ob_, false)) {
            return false;
        }
    }

    // Column-shard attn_output_b across all tp_n ranks once file reads finish (86.5 MiB temporary host RAM, freed immediately).
    auto ob_ptrs = ob_;
    auto devs_copy = devs_;
    const int tp_n = tp_n_;
    plan.after_reads([embd_fd, nl, tp_n, ob_row_shard, ob_shard, ob_offsets = std::move(ob_offsets),
                      ob_ptrs = std::move(ob_ptrs), devs_copy = std::move(devs_copy)](std::string& e) -> bool {
        std::vector<uint8_t> full(kObFullBytes);
        std::array<std::vector<uint8_t>, kMaxTp> shards;
        for (int r = 0; r < tp_n; ++r) shards[(size_t) r].resize(ob_shard);
        for (int il = 0; il < nl; ++il) {
            if (!platform::pread_all(embd_fd, full.data(), full.size(), ob_offsets[(size_t) il])) {
                e = "tp_attn: failed reading attn_output_b.weight at layer " + std::to_string(il);
                return false;
            }
            for (int row = 0; row < kAttnEmbd; ++row) {
                const uint8_t* src_row = full.data() + (size_t) row * kObRowBytes;
                for (int r = 0; r < tp_n; ++r) {
                    std::memcpy(shards[(size_t) r].data() + (size_t) row * ob_row_shard,
                                src_row + (size_t) r * ob_row_shard, ob_row_shard);
                }
            }
            for (int r = 0; r < tp_n; ++r) {
                core::OnDevice here(devs_copy[(size_t) r]);
                if (cudaMemcpy(ob_ptrs[(size_t) r][(size_t) il], shards[(size_t) r].data(), ob_shard,
                               cudaMemcpyHostToDevice) != cudaSuccess) {
                    e = "tp_attn: failed uploading attn_output_b shard " + std::to_string(r) + " at layer " +
                        std::to_string(il);
                    return false;
                }
            }
        }
        return true;
    });

    const uint64_t per_lyr_full = kQbFullBytes + kOaFullBytes + kObFullBytes;
    peer_weight_bytes_ = (uint64_t) nl * (per_lyr_full / (uint64_t) tp_n_);
    freed_gpu0_bytes_ = (uint64_t) nl * (per_lyr_full - per_lyr_full / (uint64_t) tp_n_);
    return true;
}

bool TpAttn::init_standalone(const std::vector<int>& devs, int n_layers, int max_rows,
                             const std::vector<const void*>& h_qb, const std::vector<const void*>& h_oa,
                             const std::vector<const void*>& h_ob, std::string& err) {
    if ((int) h_qb.size() != n_layers || (int) h_oa.size() != n_layers || (int) h_ob.size() != n_layers) {
        err = "tp_attn: weight vector size mismatch";
        return false;
    }
    if (!init_common(devs, n_layers, max_rows, err)) return false;

    const size_t qb_shard = kQbFullBytes / (size_t) tp_n_;
    const size_t oa_shard = kOaFullBytes / (size_t) tp_n_;
    const size_t ob_row_shard = kObRowBytes / (size_t) tp_n_;
    const size_t ob_shard = kObFullBytes / (size_t) tp_n_;

    std::vector<uint8_t> ob_tmp(ob_shard);
    for (int il = 0; il < n_layers; ++il) {
        const auto* qb_src = static_cast<const uint8_t*>(h_qb[(size_t) il]);
        const auto* oa_src = static_cast<const uint8_t*>(h_oa[(size_t) il]);
        const auto* ob_src = static_cast<const uint8_t*>(h_ob[(size_t) il]);
        for (int r = 0; r < tp_n_; ++r) {
            core::OnDevice here(devs_[(size_t) r]);
            auto alloc_copy = [&](void*& dst, const void* src, size_t bytes) -> bool {
                if (cudaMalloc(&dst, bytes) != cudaSuccess) return false;
                if (r == 0) owned_rank0_.push_back(dst);
                else peer_allocs_[(size_t) r].push_back(dst);
                return cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
            };
            for (int row = 0; row < kAttnEmbd; ++row) {
                std::memcpy(ob_tmp.data() + (size_t) row * ob_row_shard,
                            ob_src + (size_t) row * kObRowBytes + (size_t) r * ob_row_shard, ob_row_shard);
            }
            if (!alloc_copy(qb_[(size_t) r][(size_t) il], qb_src + (size_t) r * qb_shard, qb_shard) ||
                !alloc_copy(oa_[(size_t) r][(size_t) il], oa_src + (size_t) r * oa_shard, oa_shard) ||
                !alloc_copy(ob_[(size_t) r][(size_t) il], ob_tmp.data(), ob_shard)) {
                err = "tp_attn: standalone weight upload failed on GPU " + std::to_string(devs_[(size_t) r]);
                return false;
            }
        }
    }
    return true;
}

void TpAttn::evict_single_r(int R) {
    if (R < 1 || R > max_rows_) return;
    for (int r = 1; r < tp_n_; ++r) {
        core::OnDevice here(devs_[(size_t) r]);
        for (int il = 0; il < n_layers_; ++il) {
            PeerGraphEntry& sge = peer_graphs_[(size_t) r][(size_t) il * (size_t) (max_rows_ + 1) + (size_t) R];
            if (sge.exec) {
                cudaGraphExecDestroy(sge.exec);
                sge.exec = nullptr;
                sge.q_dst = nullptr;
            }
        }
    }
    if ((size_t) R < single_r_tick_.size()) single_r_tick_[(size_t) R] = 0;
}

void TpAttn::evict_win_r(int R) {
    if (R < 1 || R > max_rows_) return;
    for (int r = 1; r < tp_n_; ++r) {
        core::OnDevice here(devs_[(size_t) r]);
        PeerGraphEntry& ge = peer_win_graphs_[(size_t) r][(size_t) R];
        if (ge.exec) {
            cudaGraphExecDestroy(ge.exec);
            ge.exec = nullptr;
            ge.q_dst = nullptr;
            ge.last_used = 0;
        }
    }
}

bool TpAttn::prepare_peers(int il, int R, float* d_q_dst_gpu0, const RopeTable& rope, std::string& err) {
    if (R < 1 || R > max_rows_ || il < 0 || il >= n_layers_) {
        err = "tp_attn: prepare_peers out of range (il=" + std::to_string(il) + ", R=" + std::to_string(R) + ")";
        return false;
    }
    const size_t idx = (size_t) il * (size_t) (max_rows_ + 1) + (size_t) R;
    bool need_capture = false;
    for (int r = 1; r < tp_n_; ++r) {
        const PeerGraphEntry& ge = peer_graphs_[(size_t) r][idx];
        if (!ge.exec || ge.q_dst != d_q_dst_gpu0) {
            need_capture = true;
            break;
        }
    }
    if (!need_capture) {
        single_r_tick_[(size_t) R] = ++graph_tick_;
        return true;
    }
    // Ensure every peer stream is completely idle before capturing/instantiating on any peer GPU to avoid
    // multi-GPU CUDA driver lock inversion against a spinning doorbell kernel on a sibling peer.
    sync_peers();
    // Enforce LRU cap on distinct R values holding 40 single-layer peer_graphs_ (~15-20 MiB per R per peer).
    if (single_r_tick_[(size_t) R] == 0) {
        size_t live = 0;
        int oldest_r = -1;
        uint64_t oldest_t = ~0ull;
        for (int q = 1; q <= max_rows_; ++q) {
            if (q != R && single_r_tick_[(size_t) q] != 0) {
                ++live;
                if (single_r_tick_[(size_t) q] < oldest_t) {
                    oldest_t = single_r_tick_[(size_t) q];
                    oldest_r = q;
                }
            }
        }
        if (live >= kMaxSinglePeerRs && oldest_r > 0) evict_single_r(oldest_r);
    }
    single_r_tick_[(size_t) R] = ++graph_tick_;
    const int H = heads_per_rank_;
    const int G = groups_per_rank_;
    const int oa_width = G * kAttnOutRank;

    for (int r = 1; r < tp_n_; ++r) {
        PeerGraphEntry& ge = peer_graphs_[(size_t) r][idx];
        if (ge.exec && ge.q_dst == d_q_dst_gpu0) continue;
        core::OnDevice here(devs_[(size_t) r]);
        cudaStream_t st = peer_stream_[(size_t) r];
        if (ge.exec) {
            cudaGraphExecDestroy(ge.exec);
            ge.exec = nullptr;
        }
        if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            err = "tp_attn: peer graph capture begin failed on GPU " + std::to_string(devs_[(size_t) r]);
            return false;
        }
        PeerCtrl* ctrl = peer_d_ctrl_[(size_t) r];
        // Phase 1: q_b -> fused RoPE + posted P2P copy into GPU 0's q_ -> signal done_qb
        tp_attn_kernels::wait_next_word(&ctrl->go_qb, &ctrl->seen_qb, d_abort_[(size_t) r], st);
        kernels::native_mmvq(kMxfp8Type, qb_[(size_t) r][(size_t) il], peer_d_qr_q8_[(size_t) r],
                             peer_d_q_local_[(size_t) r], kAttnQRank, H * kAttnHeadDim, R, st);
        tp_attn_kernels::rope_and_copy_q_local(peer_d_q_local_[(size_t) r], d_q_dst_gpu0, peer_d_qpos_[(size_t) r],
                                               rope, R, H, r * H, st);
        tp_attn_kernels::signal_seen(&d_ctrl0_->done_qb[r - 1], &ctrl->seen_qb, st);

        // Phase 2: grouped wo_a -> Q8_1 -> wo_b writing directly P2P into GPU 0's out_partial -> signal done_out
        tp_attn_kernels::wait_next_word(&ctrl->go_out, &ctrl->seen_out, d_abort_[(size_t) r], st);
        kernels::native_mxfp8_mmvq_grouped(oa_[(size_t) r][(size_t) il], peer_d_attn_q8_[(size_t) r],
                                           peer_d_oa_[(size_t) r], kAttnGroupIn, kAttnOutRank, G, R, st);
        kernels::native_quantize_q8_1(peer_d_oa_[(size_t) r], peer_d_oa_q8_[(size_t) r], oa_width, R, st);
        kernels::native_mmvq(kMxfp8Type, ob_[(size_t) r][(size_t) il], peer_d_oa_q8_[(size_t) r],
                             d_out_partial_[(size_t) r], oa_width, kAttnEmbd, R, st);
        tp_attn_kernels::signal_seen(&d_ctrl0_->done_out[r - 1], &ctrl->seen_out, st);

        cudaGraph_t g = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(st, &g);
        if (ce != cudaSuccess) {
            if (g) cudaGraphDestroy(g);
            err = std::string("tp_attn: peer graph capture end failed: ") + cudaGetErrorString(ce);
            return false;
        }
        const cudaError_t ci = cudaGraphInstantiateWithFlags(&ge.exec, g, 0);
        cudaGraphDestroy(g);
        if (ci != cudaSuccess) {
            err = std::string("tp_attn: peer graph instantiate failed: ") + cudaGetErrorString(ci);
            return false;
        }
        ge.q_dst = d_q_dst_gpu0;
    }
    return true;
}

bool TpAttn::launch_peers(int il, int R, std::string& err) {
    if (R < 1 || R > max_rows_ || il < 0 || il >= n_layers_) {
        err = "tp_attn: launch_peers out of range";
        return false;
    }
    const size_t idx = (size_t) il * (size_t) (max_rows_ + 1) + (size_t) R;
    for (int r = 1; r < tp_n_; ++r) {
        core::OnDevice here(devs_[(size_t) r]);
        PeerGraphEntry& ge = peer_graphs_[(size_t) r][idx];
        if (!ge.exec) {
            err = "tp_attn: launch_peers called before prepare_peers";
            return false;
        }
        const cudaError_t cl = cudaGraphLaunch(ge.exec, peer_stream_[(size_t) r]);
        if (cl != cudaSuccess) {
            err = std::string("tp_attn: peer graph launch failed: ") + cudaGetErrorString(cl);
            return false;
        }
    }
    return true;
}

bool TpAttn::arm_peers(int il, int R, float* d_q_dst_gpu0, const RopeTable& rope, std::string& err) {
    return prepare_peers(il, R, d_q_dst_gpu0, rope, err) && launch_peers(il, R, err);
}

bool TpAttn::prepare_window(int R, float* d_q_dst_gpu0, const RopeTable& rope0, const RopeTable& rope1,
                            const std::vector<int>& compress_ratio, std::string& err) {
    if (R < 1 || R > max_rows_ || (int) compress_ratio.size() < n_layers_) {
        err = "tp_attn: prepare_window out of range (R=" + std::to_string(R) + ")";
        return false;
    }
    bool need_capture = false;
    for (int r = 1; r < tp_n_; ++r) {
        const PeerGraphEntry& ge = peer_win_graphs_[(size_t) r][(size_t) R];
        if (!ge.exec || ge.q_dst != d_q_dst_gpu0) {
            need_capture = true;
            break;
        }
    }
    if (!need_capture) {
        const uint64_t t = ++graph_tick_;
        for (int r = 1; r < tp_n_; ++r) peer_win_graphs_[(size_t) r][(size_t) R].last_used = t;
        return true;
    }
    sync_peers();
    // Enforce LRU cap on 40-layer persistent peer window graphs so peer GPUs with tight headroom never OOM.
    {
        size_t live = 0;
        int oldest_r = -1;
        uint64_t oldest_t = ~0ull;
        for (int q = 1; q <= max_rows_; ++q) {
            if (q == R) continue;
            const PeerGraphEntry& pe = peer_win_graphs_[1][(size_t) q];
            if (pe.exec) {
                ++live;
                if (pe.last_used < oldest_t) {
                    oldest_t = pe.last_used;
                    oldest_r = q;
                }
            }
        }
        if (live >= kMaxWinPeerRs && oldest_r > 0) evict_win_r(oldest_r);
    }
    // Free any single-layer peer_graphs_ for this R before instantiating the 40-layer window graph.
    evict_single_r(R);
    const uint64_t win_tick = ++graph_tick_;
    const int H = heads_per_rank_;
    const int G = groups_per_rank_;
    const int oa_width = G * kAttnOutRank;

    for (int r = 1; r < tp_n_; ++r) {
        PeerGraphEntry& ge = peer_win_graphs_[(size_t) r][(size_t) R];
        if (ge.exec && ge.q_dst == d_q_dst_gpu0) continue;
        core::OnDevice here(devs_[(size_t) r]);
        cudaStream_t st = peer_stream_[(size_t) r];
        if (ge.exec) {
            cudaGraphExecDestroy(ge.exec);
            ge.exec = nullptr;
        }
        if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            err = "tp_attn: peer window graph capture begin failed on GPU " + std::to_string(devs_[(size_t) r]);
            return false;
        }
        PeerCtrl* ctrl = peer_d_ctrl_[(size_t) r];
        for (int il = 0; il < n_layers_; ++il) {
            const RopeTable& rope = compress_ratio[(size_t) il] ? rope1 : rope0;
            tp_attn_kernels::wait_next_word(&ctrl->go_qb, &ctrl->seen_qb, d_abort_[(size_t) r], st);
            kernels::native_mmvq(kMxfp8Type, qb_[(size_t) r][(size_t) il], peer_d_qr_q8_[(size_t) r],
                                 peer_d_q_local_[(size_t) r], kAttnQRank, H * kAttnHeadDim, R, st);
            tp_attn_kernels::rope_and_copy_q_local(peer_d_q_local_[(size_t) r], d_q_dst_gpu0, peer_d_qpos_[(size_t) r],
                                                   rope, R, H, r * H, st);
            tp_attn_kernels::signal_seen(&d_ctrl0_->done_qb[r - 1], &ctrl->seen_qb, st);

            tp_attn_kernels::wait_next_word(&ctrl->go_out, &ctrl->seen_out, d_abort_[(size_t) r], st);
            kernels::native_mxfp8_mmvq_grouped(oa_[(size_t) r][(size_t) il], peer_d_attn_q8_[(size_t) r],
                                               peer_d_oa_[(size_t) r], kAttnGroupIn, kAttnOutRank, G, R, st);
            kernels::native_quantize_q8_1(peer_d_oa_[(size_t) r], peer_d_oa_q8_[(size_t) r], oa_width, R, st);
            kernels::native_mmvq(kMxfp8Type, ob_[(size_t) r][(size_t) il], peer_d_oa_q8_[(size_t) r],
                                 d_out_partial_[(size_t) r], oa_width, kAttnEmbd, R, st);
            tp_attn_kernels::signal_seen(&d_ctrl0_->done_out[r - 1], &ctrl->seen_out, st);
        }
        cudaGraph_t g = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(st, &g);
        if (ce != cudaSuccess) {
            if (g) cudaGraphDestroy(g);
            err = std::string("tp_attn: peer window graph capture end failed: ") + cudaGetErrorString(ce);
            return false;
        }
        const cudaError_t ci = cudaGraphInstantiateWithFlags(&ge.exec, g, 0);
        cudaGraphDestroy(g);
        if (ci != cudaSuccess) {
            err = std::string("tp_attn: peer window graph instantiate failed: ") + cudaGetErrorString(ci);
            return false;
        }
        ge.q_dst = d_q_dst_gpu0;
        ge.last_used = win_tick;
    }
    return true;
}

bool TpAttn::launch_window(int R, std::string& err) {
    if (R < 1 || R > max_rows_) {
        err = "tp_attn: launch_window out of range";
        return false;
    }
    for (int r = 1; r < tp_n_; ++r) {
        core::OnDevice here(devs_[(size_t) r]);
        PeerGraphEntry& ge = peer_win_graphs_[(size_t) r][(size_t) R];
        if (!ge.exec) {
            err = "tp_attn: launch_window called before prepare_window";
            return false;
        }
        const cudaError_t cl = cudaGraphLaunch(ge.exec, peer_stream_[(size_t) r]);
        if (cl != cudaSuccess) {
            err = std::string("tp_attn: peer window graph launch failed: ") + cudaGetErrorString(cl);
            return false;
        }
    }
    return true;
}

bool TpAttn::arm_window(int R, float* d_q_dst_gpu0, const RopeTable& rope0, const RopeTable& rope1,
                        const std::vector<int>& compress_ratio, std::string& err) {
    return prepare_window(R, d_q_dst_gpu0, rope0, rope1, compress_ratio, err) && launch_window(R, err);
}

void TpAttn::enqueue_qb_rank0(int il, int R, const void* d_qr_q8, const int32_t* d_qpos, const RopeTable& rope,
                              float* d_q_dst_gpu0, void* stream) const {
    tp_attn_kernels::PeerVoidPtrs dst_qr{};
    tp_attn_kernels::PeerI32Ptrs dst_qpos{};
    tp_attn_kernels::PeerU32Ptrs dst_go{};
    for (int p = 0; p < n_peers_; ++p) {
        const size_t r = (size_t) (p + 1);
        dst_qr.p[p] = peer_d_qr_q8_[r];
        dst_qpos.p[p] = peer_d_qpos_[r];
        dst_go.p[p] = &peer_d_ctrl_[r]->go_qb;
    }
    tp_attn_kernels::push_qb_and_signal(d_qr_q8, d_qpos, dst_qr, dst_qpos, dst_go, n_peers_, R, &d_ctrl0_->seq_qb,
                                        stream);
    const int H = heads_per_rank_;
    kernels::native_mmvq(kMxfp8Type, qb_[0][(size_t) il], d_qr_q8, d_q_local0_, kAttnQRank, H * kAttnHeadDim, R, stream);
    tp_attn_kernels::rope_and_copy_q_local(d_q_local0_, d_q_dst_gpu0, d_qpos, rope, R, H, 0, stream);
    tp_attn_kernels::wait_done_mask(d_ctrl0_->done_qb, &d_ctrl0_->seq_qb, peer_mask_, d_abort_[0], stream);
}

void TpAttn::enqueue_out_rank0(int il, int R, const void* d_attn_q8, float* d_out_dst_gpu0, void* stream) const {
    tp_attn_kernels::PeerVoidPtrs dst_q8{};
    tp_attn_kernels::PeerU32Ptrs dst_go{};
    for (int p = 0; p < n_peers_; ++p) {
        const size_t r = (size_t) (p + 1);
        dst_q8.p[p] = peer_d_attn_q8_[r];
        dst_go.p[p] = &peer_d_ctrl_[r]->go_out;
    }
    const int G = groups_per_rank_;
    const int oa_width = G * kAttnOutRank;
    tp_attn_kernels::scatter_attn_q8(d_attn_q8, d_attn_q8_0_, dst_q8, n_peers_, G, R, stream);
    tp_attn_kernels::inc_and_signal_peers(&d_ctrl0_->seq_out, dst_go, n_peers_, stream);

    kernels::native_mxfp8_mmvq_grouped(oa_[0][(size_t) il], d_attn_q8_0_, d_oa_0_, kAttnGroupIn, kAttnOutRank, G, R,
                                       stream);
    kernels::native_quantize_q8_1(d_oa_0_, d_oa_q8_0_, oa_width, R, stream);
    kernels::native_mmvq(kMxfp8Type, ob_[0][(size_t) il], d_oa_q8_0_, d_out_partial_[0], oa_width, kAttnEmbd, R, stream);

    tp_attn_kernels::wait_done_mask(d_ctrl0_->done_out, &d_ctrl0_->seq_out, peer_mask_, d_abort_[0], stream);
    tp_attn_kernels::reduce_sum_f32(d_out_partial_[0], d_out_partial_[1],
                                    tp_n_ > 2 ? d_out_partial_[2] : nullptr,
                                    tp_n_ > 3 ? d_out_partial_[3] : nullptr,
                                    tp_n_, d_out_dst_gpu0, (int64_t) R * kAttnEmbd, stream);
}

void TpAttn::sync_peers() const {
    for (int r = 1; r < tp_n_; ++r) {
        core::OnDevice here(devs_[(size_t) r]);
        if (peer_stream_[(size_t) r]) (void) cudaStreamSynchronize(peer_stream_[(size_t) r]);
    }
}

void TpAttn::abort_and_sync() {
    if (h_abort_) {
        *h_abort_ = 1u;
        std::atomic_thread_fence(std::memory_order_release);
    }
    if (!devs_.empty()) {
        core::OnDevice here(devs_[0]);
        (void) cudaDeviceSynchronize();
    }
    for (int r = 1; r < tp_n_; ++r) {
        core::OnDevice here(devs_[(size_t) r]);
        if (peer_stream_[(size_t) r]) (void) cudaStreamSynchronize(peer_stream_[(size_t) r]);
    }
    if (h_abort_) {
        *h_abort_ = 0u;
        std::atomic_thread_fence(std::memory_order_release);
    }
    if (!devs_.empty() && d_ctrl0_) {
        core::OnDevice here(devs_[0]);
        (void) cudaMemset(d_ctrl0_, 0, sizeof(RankCtrl0));
        (void) cudaDeviceSynchronize();
    }
    for (int r = 1; r < tp_n_; ++r) {
        if (!peer_d_ctrl_[(size_t) r]) continue;
        core::OnDevice here(devs_[(size_t) r]);
        (void) cudaMemset(peer_d_ctrl_[(size_t) r], 0, sizeof(PeerCtrl));
        (void) cudaStreamSynchronize(peer_stream_[(size_t) r]);
    }
}

bool TpAttn::open_prefill(std::string& err) {
    if (prefill_open_) return true;
    sync_peers();
    namespace mmq = basalt::prefill::mmq;
    const int S = kPrefillSub;
    const int H = heads_per_rank_;
    const int G = groups_per_rank_;
    const size_t xq_b = std::max({mmq::q8_bytes(S, kAttnQRank), mmq::q8_bytes((int64_t) S * G, kAttnGroupIn),
                                  mmq::q8_bytes(S, G * kAttnOutRank), (size_t) 1 << 16});
    const size_t buf_b = (size_t) S * (size_t) H * kAttnHeadDim * sizeof(float);
    const size_t oa_b = (size_t) S * (size_t) G * kAttnOutRank * sizeof(float);
    const size_t out_b = (size_t) S * kAttnEmbd * sizeof(float);
    const size_t idx_elems = (size_t) G * S + (size_t) G + 4;

    auto fail_cleanup = [&](const std::string& msg) {
        for (int r = 0; r < tp_n_; ++r) {
            core::OnDevice here(devs_[(size_t) r]);
            (void) cudaGetLastError();
        }
        close_prefill();
        err = msg;
        return false;
    };

    for (int r = 0; r < tp_n_; ++r) {
        core::OnDevice here(devs_[(size_t) r]);
        PrefillRank& pr = pf_[(size_t) r];
        auto alloc_d = [](auto** p, size_t bytes) -> bool {
            void* v = nullptr;
            if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
            cudaMemset(v, 0, bytes);
            *p = reinterpret_cast<decltype(*p)>(v);
            return true;
        };
        if (!alloc_d(&pr.xq, xq_b) || !alloc_d(&pr.buf, buf_b) || !alloc_d(&pr.oa, oa_b) ||
            !alloc_d(&pr.out, out_b) || !alloc_d(&pr.ident, (size_t) S * sizeof(int32_t))) {
            return fail_cleanup("tp_attn: out of device memory opening prefill scratch on GPU " +
                                std::to_string(devs_[(size_t) r]));
        }
        for (PrefillIdxSlot& sl : pr.idx) {
            if (!alloc_d(&sl.wo_ids, idx_elems * sizeof(int32_t)) ||
                cudaHostAlloc((void**) &sl.h_idx, idx_elems * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess) {
                return fail_cleanup("tp_attn: out of device memory opening prefill index scratch on GPU " +
                                    std::to_string(devs_[(size_t) r]));
            }
            sl.bounds = sl.wo_ids + (size_t) G * S;
            sl.n = -1;
        }
        if (r > 0) {
            if (!alloc_d(&pr.qr, (size_t) S * kAttnQRank * sizeof(float)) ||
                !alloc_d(&pr.pos, (size_t) S * sizeof(int32_t))) {
                return fail_cleanup("tp_attn: out of device memory opening peer prefill buffers on GPU " +
                                    std::to_string(devs_[(size_t) r]));
            }
        }
        pr.ctx = std::make_unique<mmq::Context>();
        mmq::iota(pr.ident, S, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            return fail_cleanup("tp_attn: prefill iota failed on GPU " + std::to_string(devs_[(size_t) r]));
        }
    }

    // GPU 0 holds peer partial output buffers [1..tp_n-1]; rank 0 uses pf_[0].out directly.
    {
        core::OnDevice here(devs_[0]);
        pf_out_partial_[0] = pf_[0].out;
        for (int r = 1; r < tp_n_; ++r) {
            if (cudaMalloc((void**) &pf_out_partial_[(size_t) r], out_b) != cudaSuccess) {
                return fail_cleanup("tp_attn: out of device memory allocating prefill partial outputs on GPU " +
                                    std::to_string(devs_[0]));
            }
        }
    }
    prefill_open_ = true;
    return true;
}

void TpAttn::close_prefill() {
    if (!devs_.empty()) {
        core::OnDevice here(devs_[0]);
        for (int r = 1; r < tp_n_; ++r) {
            if (pf_out_partial_[(size_t) r]) {
                cudaFree(pf_out_partial_[(size_t) r]);
                pf_out_partial_[(size_t) r] = nullptr;
            }
        }
        pf_out_partial_[0] = nullptr;
    }
    for (int r = 0; r < tp_n_; ++r) {
        if ((size_t) r >= devs_.size()) break;
        core::OnDevice here(devs_[(size_t) r]);
        PrefillRank& pr = pf_[(size_t) r];
        if (r > 0 && peer_stream_[(size_t) r]) (void) cudaStreamSynchronize(peer_stream_[(size_t) r]);
        pr.ctx.reset();
        for (PrefillIdxSlot& sl : pr.idx) {
            if (sl.h_idx) cudaFreeHost(sl.h_idx);
            if (sl.wo_ids) cudaFree(sl.wo_ids);
        }
        if (pr.xq) cudaFree(pr.xq);
        if (pr.buf) cudaFree(pr.buf);
        if (pr.oa) cudaFree(pr.oa);
        if (pr.out) cudaFree(pr.out);
        if (pr.qr) cudaFree(pr.qr);
        if (pr.pos) cudaFree(pr.pos);
        if (pr.ident) cudaFree(pr.ident);
        pr = {};
    }
    prefill_open_ = false;
}

const TpAttn::PrefillIdxSlot& TpAttn::select_prefill_idx(int rank, int n, cudaStream_t st) {
    PrefillIdxSlot& sl = pf_[(size_t) rank].idx[n == kPrefillSub ? 0 : 1];
    if (sl.n == n) return sl;
    if (sl.n != -1) (void) cudaStreamSynchronize(st);
    const int G = groups_per_rank_;
    int32_t* h = sl.h_idx;
    for (int g = 0; g < G; ++g)
        for (int t = 0; t < n; ++t) h[(size_t) g * n + t] = t * G + g;
    int32_t* bd = h + (size_t) G * kPrefillSub;
    bd[0] = 0;
    bd[1] = n;
    for (int g = 0; g <= G; ++g) bd[2 + g] = g * n;
    const size_t total = ((size_t) G * kPrefillSub + (size_t) G + 3) * sizeof(int32_t);
    cudaMemcpyAsync(sl.wo_ids, h, total, cudaMemcpyHostToDevice, st);
    sl.n = n;
    return sl;
}

bool TpAttn::prefill_qb(int il, int S, const float* d_qr_gpu0, const int32_t* d_pos_gpu0, const RopeTable& rope,
                        float* d_q_gpu0, void* stream0, std::string& err) {
    if (!prefill_open_ && !open_prefill(err)) return false;
    namespace mmq = basalt::prefill::mmq;
    cudaStream_t st0 = (cudaStream_t) stream0;
    const int H = heads_per_rank_;

    for (int t0 = 0; t0 < S; t0 += kPrefillSub) {
        const int n = std::min(kPrefillSub, S - t0);
        const float* qr_tile = d_qr_gpu0 + (size_t) t0 * kAttnQRank;
        const int32_t* pos_tile = d_pos_gpu0 + t0;
        float* q_tile = d_q_gpu0 + (size_t) t0 * (kAttnHeads * kAttnHeadDim);

        // Posted P2P copy of qr and pos tiles from GPU 0 to each peer on stream0 before releasing peers.
        {
            core::OnDevice here(devs_[0]);
            for (int r = 1; r < tp_n_; ++r) {
                if (cudaMemcpyPeerAsync(pf_[(size_t) r].qr, devs_[(size_t) r], qr_tile, devs_[0],
                                        (size_t) n * kAttnQRank * sizeof(float), st0) != cudaSuccess ||
                    cudaMemcpyPeerAsync(pf_[(size_t) r].pos, devs_[(size_t) r], pos_tile, devs_[0],
                                        (size_t) n * sizeof(int32_t), st0) != cudaSuccess) {
                    err = "tp_attn: prefill_qb P2P push failed";
                    return false;
                }
            }
            if (cudaEventRecord(ev_go_, st0) != cudaSuccess) {
                err = "tp_attn: prefill_qb event record failed";
                return false;
            }
        }

        // Launch peers first so they overlap rank 0's MMQ GEMM.
        for (int r = 1; r < tp_n_; ++r) {
            core::OnDevice here(devs_[(size_t) r]);
            cudaStream_t pst = peer_stream_[(size_t) r];
            PrefillRank& pr = pf_[(size_t) r];
            if (cudaStreamWaitEvent(pst, ev_go_, 0) != cudaSuccess) {
                err = "tp_attn: prefill_qb wait event failed";
                return false;
            }
            const PrefillIdxSlot& sl = select_prefill_idx(r, n, pst);
            mmq::quantize(pr.qr, nullptr, pr.xq, kMxfp8Type, kAttnQRank, kAttnQRank, n, pst);
            mmq::Product p;
            p.w = qb_[(size_t) r][(size_t) il];
            p.type = kMxfp8Type;
            p.w_rows = H * kAttnHeadDim;
            p.w_cols = kAttnQRank;
            p.expert_bytes = mmq::matrix_bytes(kMxfp8Type, p.w_rows, p.w_cols);
            p.n = 1;
            p.xq = pr.xq;
            p.bounds = sl.bounds;
            p.ids = pr.ident;
            p.total_rows = n;
            p.max_rows = n;
            p.dst = pr.buf;
            p.ld_dst = H * kAttnHeadDim;
            pr.ctx->run(p, pst);
            rope_rows(pr.buf, n * H, kAttnHeadDim, H, pr.pos, rope, false, pst);
            tp_attn_kernels::copy_q_local(pr.buf, q_tile, n, H, r * H, pst);
            if (cudaEventRecord(peer_ev_done_[(size_t) r], pst) != cudaSuccess) {
                err = "tp_attn: prefill_qb peer done event failed";
                return false;
            }
        }

        // Rank 0 runs locally on stream0, then waits on peers.
        {
            core::OnDevice here(devs_[0]);
            PrefillRank& pr0 = pf_[0];
            const PrefillIdxSlot& sl = select_prefill_idx(0, n, st0);
            mmq::quantize(qr_tile, nullptr, pr0.xq, kMxfp8Type, kAttnQRank, kAttnQRank, n, st0);
            mmq::Product p;
            p.w = qb_[0][(size_t) il];
            p.type = kMxfp8Type;
            p.w_rows = H * kAttnHeadDim;
            p.w_cols = kAttnQRank;
            p.expert_bytes = mmq::matrix_bytes(kMxfp8Type, p.w_rows, p.w_cols);
            p.n = 1;
            p.xq = pr0.xq;
            p.bounds = sl.bounds;
            p.ids = pr0.ident;
            p.total_rows = n;
            p.max_rows = n;
            p.dst = pr0.buf;
            p.ld_dst = H * kAttnHeadDim;
            pr0.ctx->run(p, st0);
            rope_rows(pr0.buf, n * H, kAttnHeadDim, H, pos_tile, rope, false, st0);
            tp_attn_kernels::copy_q_local(pr0.buf, q_tile, n, H, 0, st0);
            for (int r = 1; r < tp_n_; ++r) {
                if (cudaStreamWaitEvent(st0, peer_ev_done_[(size_t) r], 0) != cudaSuccess) {
                    err = "tp_attn: prefill_qb join failed";
                    return false;
                }
            }
        }
    }
    return true;
}

bool TpAttn::prefill_out(int il, int S, const float* d_attn_gpu0, float* d_out_gpu0, void* stream0, std::string& err) {
    if (!prefill_open_ && !open_prefill(err)) return false;
    namespace mmq = basalt::prefill::mmq;
    cudaStream_t st0 = (cudaStream_t) stream0;
    const int G = groups_per_rank_;
    const int oa_width = G * kAttnOutRank;

    for (int t0 = 0; t0 < S; t0 += kPrefillSub) {
        const int n = std::min(kPrefillSub, S - t0);
        const float* attn_tile = d_attn_gpu0 + (size_t) t0 * (kAttnHeads * kAttnHeadDim);
        float* out_tile = d_out_gpu0 + (size_t) t0 * kAttnEmbd;

        // Scatter [n][8][4096] FP32 into rank 0 local buf and peer bufs via posted P2P writes.
        {
            core::OnDevice here(devs_[0]);
            tp_attn_kernels::PeerF32Ptrs dst_peers{};
            for (int p = 0; p < n_peers_; ++p) dst_peers.p[p] = pf_[(size_t) (p + 1)].buf;
            tp_attn_kernels::scatter_attn_f32(attn_tile, pf_[0].buf, dst_peers, n_peers_, G, n, st0);
            if (cudaEventRecord(ev_go_, st0) != cudaSuccess) {
                err = "tp_attn: prefill_out event record failed";
                return false;
            }
        }

        // Launch peers: wo_a (G groups) -> wo_b (column shard) -> posted P2P copy to pf_out_partial_[r].
        for (int r = 1; r < tp_n_; ++r) {
            core::OnDevice here(devs_[(size_t) r]);
            cudaStream_t pst = peer_stream_[(size_t) r];
            PrefillRank& pr = pf_[(size_t) r];
            if (cudaStreamWaitEvent(pst, ev_go_, 0) != cudaSuccess) {
                err = "tp_attn: prefill_out wait event failed";
                return false;
            }
            const PrefillIdxSlot& sl = select_prefill_idx(r, n, pst);
            mmq::quantize(pr.buf, sl.wo_ids, pr.xq, kMxfp8Type, kAttnGroupIn, kAttnGroupIn, (int64_t) G * n, pst);
            mmq::Product pa;
            pa.w = oa_[(size_t) r][(size_t) il];
            pa.type = kMxfp8Type;
            pa.w_rows = kAttnOutRank;
            pa.w_cols = kAttnGroupIn;
            pa.expert_bytes = mmq::matrix_bytes(kMxfp8Type, kAttnOutRank, kAttnGroupIn);
            pa.n = G;
            pa.xq = pr.xq;
            pa.bounds = sl.bounds + 2;
            pa.ids = sl.wo_ids;
            pa.total_rows = (int64_t) G * n;
            pa.max_rows = n;
            pa.dst = pr.oa;
            pa.ld_dst = kAttnOutRank;
            pr.ctx->run(pa, pst);

            mmq::quantize(pr.oa, nullptr, pr.xq, kMxfp8Type, oa_width, oa_width, n, pst);
            mmq::Product pb;
            pb.w = ob_[(size_t) r][(size_t) il];
            pb.type = kMxfp8Type;
            pb.w_rows = kAttnEmbd;
            pb.w_cols = oa_width;
            pb.expert_bytes = mmq::matrix_bytes(kMxfp8Type, kAttnEmbd, oa_width);
            pb.n = 1;
            pb.xq = pr.xq;
            pb.bounds = sl.bounds;
            pb.ids = pr.ident;
            pb.total_rows = n;
            pb.max_rows = n;
            pb.dst = pr.out;
            pb.ld_dst = kAttnEmbd;
            pr.ctx->run(pb, pst);

            tp_attn_kernels::copy_1d_f4(pr.out, pf_out_partial_[(size_t) r], (int64_t) n * kAttnEmbd, pst);
            if (cudaEventRecord(peer_ev_done_[(size_t) r], pst) != cudaSuccess) {
                err = "tp_attn: prefill_out peer done event failed";
                return false;
            }
        }

        // Rank 0 runs locally, joins peers, and sums partials in strict rank order.
        {
            core::OnDevice here(devs_[0]);
            PrefillRank& pr0 = pf_[0];
            const PrefillIdxSlot& sl = select_prefill_idx(0, n, st0);
            mmq::quantize(pr0.buf, sl.wo_ids, pr0.xq, kMxfp8Type, kAttnGroupIn, kAttnGroupIn, (int64_t) G * n, st0);
            mmq::Product pa;
            pa.w = oa_[0][(size_t) il];
            pa.type = kMxfp8Type;
            pa.w_rows = kAttnOutRank;
            pa.w_cols = kAttnGroupIn;
            pa.expert_bytes = mmq::matrix_bytes(kMxfp8Type, kAttnOutRank, kAttnGroupIn);
            pa.n = G;
            pa.xq = pr0.xq;
            pa.bounds = sl.bounds + 2;
            pa.ids = sl.wo_ids;
            pa.total_rows = (int64_t) G * n;
            pa.max_rows = n;
            pa.dst = pr0.oa;
            pa.ld_dst = kAttnOutRank;
            pr0.ctx->run(pa, st0);

            mmq::quantize(pr0.oa, nullptr, pr0.xq, kMxfp8Type, oa_width, oa_width, n, st0);
            mmq::Product pb;
            pb.w = ob_[0][(size_t) il];
            pb.type = kMxfp8Type;
            pb.w_rows = kAttnEmbd;
            pb.w_cols = oa_width;
            pb.expert_bytes = mmq::matrix_bytes(kMxfp8Type, kAttnEmbd, oa_width);
            pb.n = 1;
            pb.xq = pr0.xq;
            pb.bounds = sl.bounds;
            pb.ids = pr0.ident;
            pb.total_rows = n;
            pb.max_rows = n;
            pb.dst = pr0.out;
            pb.ld_dst = kAttnEmbd;
            pr0.ctx->run(pb, st0);

            for (int r = 1; r < tp_n_; ++r) {
                if (cudaStreamWaitEvent(st0, peer_ev_done_[(size_t) r], 0) != cudaSuccess) {
                    err = "tp_attn: prefill_out join failed";
                    return false;
                }
            }
            tp_attn_kernels::reduce_sum_f32(pf_out_partial_[0], pf_out_partial_[1],
                                            tp_n_ > 2 ? pf_out_partial_[2] : nullptr,
                                            tp_n_ > 3 ? pf_out_partial_[3] : nullptr,
                                            tp_n_, out_tile, (int64_t) n * kAttnEmbd, st0);
        }
    }
    return true;
}

}  // namespace basalt::models::deepseek41
