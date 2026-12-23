// src/models/deepseek41/prefill_ffn_ahead.cpp - PrefillFfnImpl peer share (single- and multi-peer), expert
// read-ahead and the prefetch loop.
#include "models/deepseek41/prefill_ffn_internal.hpp"
#include "basalt/ggml/ggml.h"

namespace basalt::models::deepseek41 {

// The second card that computes layer `tl`'s peer experts in --gpu-mode peer or --gpu-mode split, or null without one.
StqPeerPrefill* PrefillFfnImpl::stq_peer_for(int tl) const {
    if (!stq_peers_.empty() && tier_) {
        if (tl < 0 || (size_t) tl >= (size_t) g_.n_layers) return nullptr;
        const int idx = tier_->peer_card_index(tl);
        if (idx >= 0 && (size_t) idx < stq_peers_.size() && stq_peers_[(size_t) idx])
            return stq_peers_[(size_t) idx].get();
    }
    return split_stq_;
}

const prefill::ShareRates* PrefillFfnImpl::stq_share_rates_for(int tl) const {
    if (tier_)
        if (const prefill::ShareRates* r = tier_->share_rates_for(tl)) return r;
    return split_stq_ ? &split_stq_rates_ : nullptr;
}

prefill::PeerShare* PrefillFfnImpl::active_share(int tl) const {
    if (tier_)
        if (prefill::PeerShare* s = tier_->share_for(tl)) return s;
    return split_share_;
}

void PrefillFfnImpl::ensure_multi_peer() {
    if (mp_init_ || !multi_peer()) return;
    mp_init_ = true;
    const int P = std::min(tier_->peer_share_count(), PeerAccs::kMax);
    if (P < 2) return;
    core::OnDevice here(device_);
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    // Size pool to at least kHomeChunk so the one-time pinned allocation happens once per process, not per prompt.
    const int pool_cap = std::max(cap_, prefillp::kHomeChunk);
    const size_t xq_bytes = basalt::prefill::mmq::q8_bytes((int64_t) pool_cap, g_.n_embd);
    const size_t w_bytes = (size_t) pool_cap * (size_t) g_.n_used * sizeof(float);
    auto& pool = MultiPeerHostPool::instance();
    bool act_ok =
        cudaStreamCreateWithPriority(&s_xq_, cudaStreamNonBlocking, hi) == cudaSuccess &&
        cudaStreamCreateWithPriority(&s_ret_, cudaStreamNonBlocking, hi) == cudaSuccess &&
        cudaEventCreateWithFlags(&ev_xq_quant_, cudaEventDisableTiming) == cudaSuccess &&
        cudaEventCreateWithFlags(&ev_xq_src_, cudaEventDisableTiming) == cudaSuccess &&
        cudaEventCreateWithFlags(&ev_ret_ready_, cudaEventDisableTiming) == cudaSuccess &&
        cudaEventCreateWithFlags(&ev_xq_ready_[0], cudaEventDisableTiming) == cudaSuccess &&
        cudaEventCreateWithFlags(&ev_xq_ready_[1], cudaEventDisableTiming) == cudaSuccess &&
        cudaEventCreateWithFlags(&ev_ret_done_[0], cudaEventDisableTiming) == cudaSuccess &&
        cudaEventCreateWithFlags(&ev_ret_done_[1], cudaEventDisableTiming) == cudaSuccess &&
        pool.acquire_act(xq_bytes, w_bytes, h_xq_, h_w_);
    mp_shared_act_ = act_ok && xq_tok_ != nullptr;
    if (act_ok) {
        const size_t acc_bytes = (size_t) pool_cap * (size_t) g_.n_embd * sizeof(float);
        mp_host_reduce_ = pool.acquire_red(P, acc_bytes, h_acc_, h_acc_sum_);
    }
}

bool PrefillFfnImpl::broadcast_shared_act(int il, int T, int buf, const float* x, const float* w, cudaStream_t st,
                                          void* input_ready_event, prefill::PeerShare::SharedAct& out_act,
                                          std::string& err) {
    out_act = {};
    if (!mp_shared_act_) return true;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const size_t act_copy = (size_t) T * (basalt::prefill::mmq::q8_bytes(1, g_.n_embd) -
                                          basalt::prefill::mmq::q8_bytes(0, g_.n_embd));
    cudaEvent_t src_ev = (cudaEvent_t) input_ready_event;
    if (!src_ev) {
        if (cudaEventRecord(ev_xq_src_, st) != cudaSuccess) {
            err = "deepseek41: failed to record shared activation event";
            return false;
        }
        src_ev = ev_xq_src_;
    }
    const int P = std::min(tier_->peer_share_count(), PeerAccs::kMax);
    cudaStreamWaitEvent(s_xq_, src_ev, 0);
    for (int c = 0; c < P; ++c) {
        if (mp_buf_used_[buf][c]) {
            if (prefill::PeerShare* sh = tier_->peer_share_at(c)) {
                if (void* ev = sh->input_done_event()) cudaStreamWaitEvent(s_xq_, (cudaEvent_t) ev, 0);
            }
            mp_buf_used_[buf][c] = false;
        }
    }
    basalt::prefill::mmq::quantize(x, nullptr, xq_tok_, el.gu_type, g_.n_embd, g_.n_embd, T, s_xq_);
    cudaEventRecord(ev_xq_quant_, s_xq_);
    cudaMemcpyAsync(h_xq_[buf], xq_tok_, act_copy, cudaMemcpyDeviceToHost, s_xq_);
    if (w) cudaMemcpyAsync(h_w_[buf], w, (size_t) T * (size_t) g_.n_used * sizeof(float), cudaMemcpyDeviceToHost, s_xq_);
    cudaEventRecord(ev_xq_ready_[buf], s_xq_);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        err = std::string("deepseek41: shared activation broadcast failed: ") + cudaGetErrorString(e);
        return false;
    }
    out_act.hxq = h_xq_[buf];
    out_act.hw = w ? h_w_[buf] : nullptr;
    out_act.ready_ev = (void*) ev_xq_ready_[buf];
    return true;
}

bool PrefillFfnImpl::finish_host_reduce(const std::vector<ActivePeer>& peers, int buf, int T, float* sum_dst,
                                        cudaStream_t st, PeerAccs& accs, std::string& err) {
    const float* srcs[PeerAccs::kMax] = {};
    int n_host = 0;
    for (const ActivePeer& ap : peers) {
        if (!ap.sh) continue;
        if (ap.host_reduce) {
            if (!ap.sh->join_host_reduce(err)) return false;
            srcs[n_host++] = h_acc_[(size_t) ap.card];
        } else {
            if (!ap.sh->join(st, err)) return false;
        }
    }
    if (n_host > 0) {
        if (cudaEventSynchronize(ev_ret_done_[buf]) != cudaSuccess) {
            err = "deepseek41: host reduce sync failed";
            return false;
        }
        const size_t elems = (size_t) T * (size_t) g_.n_embd;
        MultiPeerHostPool::summer().sum(h_acc_sum_[buf], srcs, n_host, elems);
        if (cudaMemcpyAsync(sum_dst, h_acc_sum_[buf], elems * sizeof(float), cudaMemcpyHostToDevice, s_ret_) != cudaSuccess ||
            cudaEventRecord(ev_ret_ready_, s_ret_) != cudaSuccess ||
            cudaEventRecord(ev_ret_done_[buf], s_ret_) != cudaSuccess ||
            cudaStreamWaitEvent(st, ev_ret_ready_, 0) != cudaSuccess) {
            err = "deepseek41: host reduce H2D failed";
            return false;
        }
        if (accs.n < PeerAccs::kMax) accs.ptr[accs.n++] = sum_dst;
    }
    return true;
}

// Solves min_k max(T_main, T_0, ..., T_{P-1}) across main GPU 0 and all P peer shares via binary search on makespan.
void PrefillFfnImpl::plan_multi_peer_counts(int tl, int T, int ram_count, double rows_per_ram, int64_t main_home_rows,
                                            double main_file_bytes, const std::vector<int64_t>& peer_home_rows,
                                            bool use_main_lead, bool use_peer_lead, std::vector<int>& peer_takes) const {
    const int P = std::min(tier_->peer_share_count(), PeerAccs::kMax);
    peer_takes.assign((size_t) P, 0);
    if (P <= 0 || ram_count <= 0) return;

    const prefill::ShareRates* r0p = tier_->peer_card_rates(0);
    if (!r0p || r0p->link0 <= 0.0 || r0p->rows0 <= 0.0) return;
    const double link0 = r0p->link0, rows0 = r0p->rows0, sm_hz0 = r0p->sm_hz0;

    const DevTensor* qb = m_.tensor(tier_lo_ + tl, "attn_q_b.weight");
    const double pre_cycles = (use_main_lead || use_peer_lead)
                                  ? ((qb && qb->type == GGML_TYPE_MXFP8) ? prefillp::kPreRouteCyclesMxfp8
                                                                         : prefillp::kPreRouteCycles)
                                  : 0.0;
    const double lead = sm_hz0 > 0.0 ? (double) T * pre_cycles / sm_hz0 : 0.0;
    const double main_lead = use_main_lead ? lead : 0.0;
    const double blob = (double) m_.pack().experts[(size_t) (tier_lo_ + tl)].blob_bytes;
    const double in_row =
        (double) (basalt::prefill::mmq::q8_bytes(2, g_.n_embd) - basalt::prefill::mmq::q8_bytes(1, g_.n_embd));
    const double out_row = 4.0 * (double) g_.n_embd;
    const double act_bytes = (double) T * in_row;
    const double ret_bytes = (double) T * out_row;
    // shared() overlaps the 1-shot shared activation D2H on s_xq_ whenever shared broadcast is active.
    const double t_in_0 = mp_shared_act_ ? 0.0 : (act_bytes / link0);
    // With host reduction, GPU 0 receives 1x summed [T, n_embd] AFTER all peers join (serialized outside main staging).
    const double main_ret_bytes = mp_host_reduce_ ? 0.0 : (double) P * ret_bytes;

    struct PeerInfo {
        double link = 0.0, rows = 0.0, peer_lead = 0.0;
        int64_t home_rows = 0;
        bool can_red = false;
    };
    std::vector<PeerInfo> pi((size_t) P);
    for (int c = 0; c < P; ++c) {
        const prefill::ShareRates* rc = tier_->peer_card_rates(c);
        const prefill::PeerShare* sh = tier_->peer_share_at(c);
        if (!rc || !sh || rc->link1 <= 0.0 || rc->rows1 <= 0.0) continue;
        pi[(size_t) c].link = rc->link1;
        pi[(size_t) c].rows = rc->rows1;
        const double cap_s = (double) sh->stage_capacity() * blob / rc->link1;
        pi[(size_t) c].peer_lead = (use_peer_lead && lead > 0.0 && cap_s > 0.0) ? std::min(lead, cap_s) : 0.0;
        pi[(size_t) c].home_rows = (size_t) c < peer_home_rows.size() ? peer_home_rows[(size_t) c] : 0;
        pi[(size_t) c].can_red = T > 0 && sh->can_reduce(T);
    }

    auto t_main = [&](int m) -> double {
        const double m_bytes = main_file_bytes + (double) m * blob + main_ret_bytes;
        const double m_rows = (double) main_home_rows + (double) m * rows_per_ram;
        return std::max(std::max(0.0, m_bytes / link0 - main_lead), m_rows / rows0);
    };
    auto t_peer = [&](int c, int k) -> double {
        const PeerInfo& info = pi[(size_t) c];
        if (info.link <= 0.0) return 1e30;
        const double p_rows = (double) info.home_rows + (double) k * rows_per_ram;
        if (k == 0 && info.home_rows == 0) return 0.0;
        const double in_b = std::min(act_bytes, p_rows * in_row);
        const double t_in = t_in_0 + in_b / info.link;
        const double t_h2d = std::max(0.0, (double) k * blob / info.link - info.peer_lead);
        const double t_comp = p_rows / info.rows;
        const double ret_b = (info.can_red && p_rows > (double) T) ? ret_bytes : (p_rows * out_row);
        const double t_ret = ret_b / info.link;
        return t_in + std::max(t_h2d, t_comp) + t_ret;
    };
    auto max_main_for = [&](double tau) -> int {
        if (t_main(0) > tau) return 0;
        int lo = 0, hi = ram_count;
        while (lo < hi) {
            const int mid = (lo + hi + 1) / 2;
            if (t_main(mid) <= tau) lo = mid;
            else hi = mid - 1;
        }
        return lo;
    };
    auto max_peer_for = [&](int c, double tau) -> int {
        if (pi[(size_t) c].link <= 0.0 || t_peer(c, 1) > tau) return 0;
        int lo = 1, hi = ram_count;
        while (lo < hi) {
            const int mid = (lo + hi + 1) / 2;
            if (t_peer(c, mid) <= tau) lo = mid;
            else hi = mid - 1;
        }
        return lo;
    };

    double lo = 0.0, hi = t_main(ram_count);
    for (int c = 0; c < P; ++c) hi = std::max(hi, t_peer(c, 0));
    hi = std::max(hi, 1e-6);
    for (int it = 0; it < 48; ++it) {
        const double mid = 0.5 * (lo + hi);
        int cap = max_main_for(mid);
        for (int c = 0; c < P; ++c) cap += max_peer_for(c, mid);
        if (cap >= ram_count) hi = mid;
        else lo = mid;
    }

    // Collect feasible capacities at converged tau = hi and trim down to exact ram_count.
    int main_cap = max_main_for(hi);
    std::vector<int> caps((size_t) P, 0);
    int total = main_cap;
    for (int c = 0; c < P; ++c) {
        caps[(size_t) c] = max_peer_for(c, hi);
        total += caps[(size_t) c];
    }
    // Scale proportionally when total > ram_count, keeping main's lead utilization first and filling peer shares cleanly.
    if (total > ram_count) {
        int rem = ram_count;
        // Compute peer shares first from their exact capacities (trimmed proportionally), remainder stays on main.
        int peer_sum = total - main_cap;
        if (peer_sum > 0) {
            const int want_peers = std::max(0, ram_count - main_cap);
            int taken_peers = 0;
            // If even main_cap alone could cover ram_count, still balance across all GPUs at optimal tau.
            const double scale = (double) ram_count / (double) total;
            for (int c = 0; c < P; ++c) {
                const int k = std::min(caps[(size_t) c], (int) std::floor((double) caps[(size_t) c] * scale));
                peer_takes[(size_t) c] = k;
                taken_peers += k;
            }
            int main_take = std::min(main_cap, (int) std::floor((double) main_cap * scale));
            rem = ram_count - taken_peers - main_take;
            // Distribute the last few rounding experts greedily to whichever card has the lowest resulting time.
            while (rem > 0) {
                int best = -1;
                double best_t = t_main(main_take + 1);
                for (int c = 0; c < P; ++c) {
                    if (pi[(size_t) c].link <= 0.0) continue;
                    const double tc = t_peer(c, peer_takes[(size_t) c] + 1);
                    if (tc < best_t) {
                        best_t = tc;
                        best = c;
                    }
                }
                if (best < 0) ++main_take;
                else ++peer_takes[(size_t) best];
                --rem;
            }
            (void) want_peers;
        }
    } else {
        peer_takes = caps;
    }
}

// A layer's formats and its clamped SwiGLU, for the second card.
prefill::PeerShare::Layer PrefillFfnImpl::share_layer(int il) const {
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
    prefill::PeerShare::Layer sl;
    sl.gu_type = el.gu_type;
    sl.d_type = el.d_type;
    sl.blob_bytes = el.blob_bytes;
    sl.stride = staged_stride(el);
    sl.gu_stride = sl.stride;
    sl.down_off = L.down_off;
    sl.d_stride = sl.stride;
    sl.zero_copy = el.gu_type != GGML_TYPE_NVFP4 && el.d_type != GGML_TYPE_NVFP4 && direct_weights(el, g_);
    const int n_ff = g_.n_ff_exp;
    const float limit = g_.clamp_exp[(size_t) il];
    sl.act = [n_ff, limit, el](const float* gu, float* h, const prefill::PeerShare::Launch& l, void* stream) {
        const ExpertTails tails = tails_of(el, l.stage + staged_stride(el) * (size_t) l.q0, l.bounds, l.n);
        swiglu_split_clamped(gu, h, l.rows, n_ff, limit, stream, &tails);
    };
    return sl;
}

bool PrefillFfnImpl::start_peer_on(prefill::PeerShare* sh, int il, int T, const float* x, const float* w,
                                   const std::vector<std::vector<int32_t>>& by, const std::vector<int>& peer, int64_t at,
                                   int64_t& end, int32_t* map_h, const float*& peer_acc, bool& used_host_red, void* stream,
                                   std::string& err, void* input_ready_event,
                                   const prefill::PeerShare::SharedAct* shared_act, float* host_acc_dst) {
    peer_acc = nullptr;
    used_host_red = false;
    if (!sh) {
        err = "deepseek41: missing peer share";
        return false;
    }
    const int K = g_.n_used;
    const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
    std::vector<std::vector<int32_t>> tok(peer.size()), pair_idx(peer.size());
    std::vector<prefill::PeerShare::Expert> ex;
    end = at;
    for (size_t i = 0; i < peer.size(); ++i) {
        const int e = peer[i];
        const core::ExpertTier::Source src = tier_->locate(tl, e);
        for (int32_t p : by[(size_t) e]) {
            tok[i].push_back(p / K);
            pair_idx[i].push_back(p);
            map_h[(size_t) p] = (int32_t) end++;
        }
        prefill::PeerShare::Expert x1;
        x1.blob = src.peer ? src.peer : src.pinned;
        x1.on_peer = src.peer != nullptr;
        x1.tok = tok[i].data();
        x1.pair = pair_idx[i].data();
        x1.n = (int) tok[i].size();
        ex.push_back(x1);
    }
    float* const dst = rows_ + (size_t) at * (size_t) g_.n_embd;
    prefill::PeerShare::Reduce red;
    red.w_main = w;
    red.w_count = (int64_t) T * K;
    red.acc_dst = host_acc_dst ? nullptr : dst;
    red.host_acc_dst = host_acc_dst;
    if (!sh->run(share_layer(il), x, T, ex, dst, stream, err, w ? &red : nullptr, input_ready_event, shared_act))
        return false;
    if (red.active) {
        for (size_t i = 0; i < peer.size(); ++i)
            for (int32_t p : by[(size_t) peer[i]]) map_h[(size_t) p] = -1;
        if (host_acc_dst) {
            used_host_red = true;
            end = at;   // host-reduced peer consumes 0 rows of rows_ (one shared sum slot is allocated after all peers)
        } else {
            peer_acc = dst;
            end = at + (int64_t) T;   // reduced buffer takes exactly T rows <= raw rows
        }
    }
    return true;
}

// Single-peer convenience wrapper (existing 2-GPU / split-mode path).
bool PrefillFfnImpl::start_peer(int il, int T, const float* x, const float* w, const std::vector<std::vector<int32_t>>& by,
                                const std::vector<int>& peer, int64_t at, int64_t& end, int32_t* map_h,
                                const float*& peer_acc, void* stream, std::string& err, void* input_ready_event) {
    bool unused = false;
    return start_peer_on(active_share(il - tier_lo_), il, T, x, w, by, peer, at, end, map_h, peer_acc, unused, stream,
                         err, input_ready_event);
}

// Orders layer `tl`'s experts assigned to peer `card` identically for `prepare_peer` and `routed_ahead`: up to
// `stage_capacity()` RAM experts lead so `prepare_peer` hides their host-to-device transfer during pre-route attention,
// and the remaining RAM experts interleave evenly among zero-copy peer-resident experts.
std::vector<int> PrefillFfnImpl::peer_order(int tl, int card) const {
    std::vector<int> ram, home;
    for (int e = g_.n_expert - 1; e >= 0; --e) {
        if ((int) on_peer_[(size_t) tl][(size_t) e] != card) continue;
        if (tier_->locate(tl, e).peer) home.push_back(e);
        else ram.push_back(e);
    }
    if (ram.empty() && home.empty()) return {};
    const prefill::PeerShare* sh = multi_peer() ? tier_->peer_share_at(card) : active_share(tl);
    const size_t pre_stage = sh && sh->stage_capacity() > 0 ? (size_t) sh->stage_capacity() : 12u;
    std::vector<int> out;
    out.reserve(ram.size() + home.size());
    const size_t lead = std::min(ram.size(), pre_stage);
    for (size_t i = 0; i < lead; ++i) out.push_back(ram[i]);
    const size_t rem_ram = ram.size() - lead;
    const size_t nh = home.size();
    if (rem_ram == 0) {
        out.insert(out.end(), home.begin(), home.end());
    } else if (nh == 0) {
        out.insert(out.end(), ram.begin() + (ptrdiff_t) lead, ram.end());
    } else {
        size_t ri = 0, hi = 0;
        while (ri < rem_ram || hi < nh) {
            if (hi == nh || (ri < rem_ram && (ri + 1) * nh <= (hi + 1) * rem_ram)) out.push_back(ram[lead + ri++]);
            else out.push_back(home[hi++]);
        }
    }
    return out;
}

// Starts staging the first groups of layer `il`'s peer experts before its routing (all active peers in multi-peer mode).
void PrefillFfnImpl::prepare_peer(int il) {
    const int tl = il - tier_lo_;
    const prefill::PeerShare::Layer sl = share_layer(il);
    auto prep_one = [&](prefill::PeerShare* sh, int card) {
        if (!sh) return;
        const std::vector<int> order = peer_order(tl, card);
        if (order.empty()) return;
        std::vector<prefill::PeerShare::Expert> ex;
        ex.reserve(order.size());
        for (int e : order) {
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            prefill::PeerShare::Expert x1;
            x1.blob = src.peer ? src.peer : src.pinned;
            x1.on_peer = src.peer != nullptr;
            ex.push_back(x1);
        }
        sh->prepare(sl, ex);
    };
    if (multi_peer()) {
        const int P = std::min(tier_->peer_share_count(), PeerAccs::kMax);
        for (int c = 0; c < P; ++c) prep_one(tier_->peer_share_at(c), c);
    } else {
        prep_one(active_share(tl), 0);
    }
}

// Single-peer take count (used when P == 1 or --gpu-mode split).
int PrefillFfnImpl::peer_count(int layer, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes,
                               int64_t peer_rows, int tokens, bool use_lead) const {
    const DevTensor* qb = m_.tensor(tier_lo_ + layer, "attn_q_b.weight");
    const double pre_cycles = use_lead ? ((qb && qb->type == GGML_TYPE_MXFP8) ? prefillp::kPreRouteCyclesMxfp8
                                                                               : prefillp::kPreRouteCycles)
                                       : 0.0;
    if (tier_ && tier_->share_for(layer))
        return tier_->peer_take(layer, ram_rows, main_rows, main_bytes, peer_rows, tokens, pre_cycles);
    if (!split_share_) return 0;
    const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + layer)];
    const double lead = split_rates_.sm_hz0 > 0 ? (double) tokens * pre_cycles / split_rates_.sm_hz0 : 0.0;
    const double in_row =
        (double) (basalt::prefill::mmq::q8_bytes(2, g_.n_embd) - basalt::prefill::mmq::q8_bytes(1, g_.n_embd));
    const double out_row = 4.0 * (double) g_.n_embd;
    const double act_bytes = tokens > 0 ? (double) tokens * in_row : -1.0;
    const double out_cap = (tokens > 0 && split_share_->can_reduce(tokens)) ? (double) tokens * out_row : -1.0;
    const double blob = (double) el.blob_bytes;
    const double cap_s =
        split_rates_.link1 > 0 ? (double) split_share_->stage_capacity() * blob / split_rates_.link1 : 0.0;
    const double peer_lead = (lead > 0.0 && cap_s > 0.0) ? std::min(lead, cap_s) : 0.0;
    return prefill::peer_take(split_rates_, ram_rows, main_rows, main_bytes, peer_rows, blob, in_row, out_row, lead,
                              -1.0, act_bytes, out_cap, peer_lead);
}

void prefill_ffn_detail::CpuRows::add(const Geometry& g, const PromptHost& host, const uint8_t* blob,
                                     const std::vector<int32_t>& pairs, std::vector<int32_t>& tok_row) {
    auto& j = jobs.emplace_back();
    j.blob = blob;
    for (int32_t p : pairs) {
        const int32_t token = p / g.n_used;
        int32_t& row = tok_row[(size_t) token];
        if (row < 0) {
            row = (int32_t) act_tokens.size();
            act_tokens.push_back(token);
        }
        j.nact[j.nt] = host.act + (size_t) row * kernels::cpu::kNativeActBytes;
        j.out[j.nt] = host.hrows + pair.size() * (size_t) g.n_embd;
        ++j.nt;
        pair.push_back(p);
    }
}

void prefill_ffn_detail::CpuRows::run(const PromptHost& host, const kernels::cpu::NativeFmt& fmt,
                                     kernels::cpu::ExpertPool& pool) {
    for (size_t i = 0; i < act_tokens.size(); ++i)
        kernels::cpu::native_quant_act(fmt, host.hrows + i * fmt.n_embd, host.act + i * kernels::cpu::kNativeActBytes);
    pool.run_split_multi_native(fmt, jobs.data(), (int) jobs.size());
}

// Takes out of `used` what the peer card(s) and the CPU compute, and starts them; the main card's bus carries the rest.
bool PrefillFfnImpl::plan_share(int il, int T, const float* x, const float* w, const std::vector<std::vector<int32_t>>& by,
                                std::vector<int>& used, Share& s, int32_t* map_h, void* stream, std::string& err,
                                void* input_ready_event) {
    const int K = g_.n_used;
    const int tl = il - tier_lo_;
    if ((int64_t) T * K >= prefillp::kAheadPairs) return true;
    int pinned = 0;
    for (int e : used) pinned += tier_->locate(tl, e).pinned != nullptr;
    if (pinned == 0 && !tier_->peer()) return true;
    const PromptHost& host = m_.prompt_host();
    const size_t n = (size_t) g_.n_embd;
    std::vector<uint8_t> stays((size_t) g_.n_expert, 0);
    CpuRows& cpu = s.cpu;
    const bool use_mp = multi_peer();
    if (use_mp) ensure_multi_peer();
    const bool skip_cpu = (split_share_ != nullptr || use_mp) && T >= 512;
    std::vector<int32_t> tok_row((size_t) T, -1);
    for (int c = 1; !skip_cpu && c <= kCpuRows; ++c) {
        for (int e : used) {
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            if (!src.pinned || (int) by[(size_t) e].size() != c || stays[(size_t) e]) continue;
            const int rows = (int) cpu.pair.size();
            if (rows + c > pinned - (int) cpu.jobs.size() - 1 || rows + c > host.share_rows) break;
            cpu.add(g_, host, src.pinned, by[(size_t) e], tok_row);
            stays[(size_t) e] = 1;
        }
    }

    const bool run_mp = use_mp && (T >= 32 || tier_->peer_split().on());
    const int P = run_mp ? std::min(tier_->peer_share_count(), PeerAccs::kMax) : 1;
    std::vector<std::vector<int>> peer_lists((size_t) P);
    bool any_peer = false;
    if (run_mp) {
        const ExpertLayer& el = m_.pack().experts[(size_t) il];
        const int owner_pc = tier_->peer_card_index(tl);
        std::vector<int> ram;
        std::vector<std::vector<int>> home_lists((size_t) P), ram_lists((size_t) P);
        std::vector<int64_t> peer_home_rows((size_t) P, 0);
        int64_t main_rows = 0, ram_rows_sum = 0;
        double main_bytes = 0.0;
        for (int e : used) {
            if (stays[(size_t) e]) continue;
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            const int64_t c = (int64_t) by[(size_t) e].size();
            if (src.peer) {
                const int hc = tier_->home_card(tl, e);
                if (hc >= 0 && hc < P && tier_->peer_share_at(hc) != nullptr) {
                    home_lists[(size_t) hc].push_back(e);
                    peer_home_rows[(size_t) hc] += c;
                } else {
                    main_rows += c;
                }
            } else if (src.pinned) {
                ram.push_back(e);
                ram_rows_sum += c;
            } else {
                main_rows += c;
                if (!src.dev) main_bytes += (double) el.blob_bytes;
            }
        }
        std::reverse(ram.begin(), ram.end());
        if (!ram.empty() && T >= 32) {
            std::vector<int> takes;
            const double avg_rows = (double) ram_rows_sum / (double) ram.size();
            plan_multi_peer_counts(tl, T, (int) ram.size(), avg_rows, main_rows, main_bytes, peer_home_rows,
                                   /*use_main_lead=*/false, /*use_peer_lead=*/false, takes);
            size_t off = 0;
            for (int c = 0; c < P && off < ram.size(); ++c) {
                const size_t k = std::min<size_t>((size_t) takes[(size_t) c], ram.size() - off);
                ram_lists[(size_t) c].insert(ram_lists[(size_t) c].end(), ram.begin() + (ptrdiff_t) off,
                                             ram.begin() + (ptrdiff_t) (off + k));
                off += k;
            }
            if (!mp_logged_ && tl == 0 && T >= 1024) {
                const int main_ram = (int) (ram.size() - off);
                std::string dist = "main=" + std::to_string(main_ram);
                for (int c = 0; c < P; ++c) dist += " p" + std::to_string(c) + "=" + std::to_string(takes[(size_t) c]);
                basalt::log::info("basalt deepseek41",
                                  "5-GPU peer prefill layer %d (T=%d, active_ram=%zu, owner=p%d, split=%d, mode=dynamic, shared_act=%d, host_red=%d): %s",
                                  il, T, ram.size(), owner_pc, (int) tier_->peer_split().on(), (int) mp_shared_act_,
                                  (int) mp_host_reduce_, dist.c_str());
                mp_logged_ = true;
            }
        }
        // Interleave each peer's RAM experts evenly among its own zero-copy resident homes to overlap DMA with compute.
        for (int c = 0; c < P; ++c) {
            auto& dst_list = peer_lists[(size_t) c];
            const auto& h_list = home_lists[(size_t) c];
            const auto& r_list = ram_lists[(size_t) c];
            dst_list.reserve(h_list.size() + r_list.size());
            size_t ri = 0, hi = 0;
            const size_t nr = r_list.size(), nh = h_list.size();
            while (ri < nr || hi < nh) {
                if (hi == nh || (ri < nr && (ri + 1) * nh <= (hi + 1) * nr)) dst_list.push_back(r_list[ri++]);
                else dst_list.push_back(h_list[hi++]);
            }
        }
        for (int c = 0; c < P; ++c) {
            for (int e : peer_lists[(size_t) c]) stays[(size_t) e] = 1;
            if (!peer_lists[(size_t) c].empty()) any_peer = true;
        }
    } else if (active_share(tl)) {
        const ExpertLayer& el = m_.pack().experts[(size_t) il];
        std::vector<int> ram;
        int64_t main_rows = 0, peer_rows = 0;
        double main_bytes = 0;
        for (int e : used) {
            if (stays[(size_t) e]) continue;
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            const int64_t c = (int64_t) by[(size_t) e].size();
            if (src.peer && (!tier_->peer_split().on() || tier_->home_card(tl, e) == tier_->peer_card_index(tl))) {
                peer_lists[0].push_back(e);
                peer_rows += c;
            } else if (src.pinned) {
                ram.push_back(e);
            } else {
                main_rows += c;
                if (!src.dev) main_bytes += (double) el.blob_bytes;
            }
        }
        std::reverse(ram.begin(), ram.end());
        std::vector<int64_t> ram_rows;
        for (int e : ram) ram_rows.push_back((int64_t) by[(size_t) e].size());
        const int take = peer_count(tl, ram_rows, main_rows, main_bytes, peer_rows, T, /*use_lead=*/false);
        peer_lists[0].insert(peer_lists[0].end(), ram.begin(), ram.begin() + take);
        for (int e : peer_lists[0]) stays[(size_t) e] = 1;
        any_peer = !peer_lists[0].empty();
    }

    if (cpu.pair.empty() && !any_peer) return true;
    used.erase(std::remove_if(used.begin(), used.end(), [&](int e) { return stays[(size_t) e] != 0; }), used.end());
    int64_t at = 0;
    for (int e : used) at += (int64_t) by[(size_t) e].size();

    if (any_peer) {
        s.peer_stream = stream;
        if (run_mp) {
            int n_active = 0;
            for (int c = 0; c < P; ++c) n_active += !peer_lists[(size_t) c].empty();
            const int buf = il & 1;
            prefill::PeerShare::SharedAct sact;
            const prefill::PeerShare::SharedAct* sact_p = nullptr;
            if (n_active >= 2 && mp_shared_act_) {
                if (!broadcast_shared_act(il, T, buf, x, w, (cudaStream_t) stream, input_ready_event, sact, err))
                    return false;
                sact_p = &sact;
                s.used_shared_xq = true;
            }
            const bool want_host_red = mp_host_reduce_ && n_active >= 2 && w != nullptr;
            bool any_host_red = false;
            for (int c = 0; c < P; ++c) {
                if (peer_lists[(size_t) c].empty()) continue;
                prefill::PeerShare* sh = tier_->peer_share_at(c);
                const float* acc_ptr = nullptr;
                bool used_hred = false;
                if (!start_peer_on(sh, il, T, x, w, by, peer_lists[(size_t) c], at, at, map_h, acc_ptr, used_hred,
                                   stream, err, input_ready_event, sact_p,
                                   want_host_red ? h_acc_[(size_t) c] : nullptr))
                    return false;
                if (sact_p) mp_buf_used_[buf][c] = true;
                s.peers.push_back({c, sh, used_hred});
                if (used_hred) any_host_red = true;
                else if (acc_ptr && s.peer_accs.n < PeerAccs::kMax) s.peer_accs.ptr[s.peer_accs.n++] = acc_ptr;
            }
            if (any_host_red) {
                s.host_sum_dst = rows_ + (size_t) at * n;
                s.host_sum_buf = buf;
                s.host_sum_T = T;
                at += (int64_t) T;
            }
        } else {
            const float* acc_ptr = nullptr;
            bool used_hred = false;
            prefill::PeerShare* sh = active_share(tl);
            if (!start_peer_on(sh, il, T, x, w, by, peer_lists[0], at, at, map_h, acc_ptr, used_hred, stream, err,
                               input_ready_event))
                return false;
            s.peers.push_back({0, sh, false});
            if (acc_ptr) s.peer_accs.ptr[s.peer_accs.n++] = acc_ptr;
        }
    }
    s.cpu_at = at;
    for (size_t i = 0; i < cpu.pair.size(); ++i) map_h[(size_t) cpu.pair[i]] = (int32_t) (at + (int64_t) i);
    if (cpu.pair.empty()) return true;
    if (!host.read_cpu_inputs(x, n, cpu.act_tokens, ids_st_)) {
        err = "deepseek41: reading a short read's activations failed";
        return false;
    }
    s.cpu_thread = std::thread([this, tl, &s, &host] {
        s.cpu.run(host, tier_->fmt(tl), *tier_->pool());
    });
    return true;
}

// The rows of the CPU and the peer card(s) join the others'.
bool PrefillFfnImpl::finish_share(Share& s, void* stream, std::string& err) {
    s.join();
    if (!s.peers.empty()) {
        std::vector<ActivePeer> joined;
        joined.swap(s.peers);
        if (!finish_host_reduce(joined, s.host_sum_buf, s.host_sum_T, s.host_sum_dst, (cudaStream_t) stream, s.peer_accs,
                                err))
            return false;
    }
    if (s.cpu.pair.empty()) return true;
    const size_t rows = s.cpu.pair.size(), n = (size_t) g_.n_embd;
    if (cudaMemcpyAsync(rows_ + (size_t) s.cpu_at * n, m_.prompt_host().hrows, rows * n * sizeof(float),
                        cudaMemcpyHostToDevice, (cudaStream_t) stream) != cudaSuccess) {
        err = "deepseek41: copying CPU expert outputs to the GPU failed";
        return false;
    }
    return true;
}

// Which experts of each layer each peer card computes in a long chunk: each layer's owner peer computes its zero-copy
// homes, and pinned RAM experts are balanced across main GPU 0 and ALL available peer shares to minimize makespan.
void PrefillFfnImpl::plan_peer(bool main_lead) {
    const int nl = run_layers_, K = g_.n_used, NE = g_.n_expert;
    on_peer_.assign((size_t) nl, std::vector<int8_t>((size_t) NE, (int8_t) -1));
    if (!has_share()) return;
    const bool use_mp = multi_peer();
    if (use_mp) ensure_multi_peer();
    const int P = use_mp ? std::min(tier_->peer_share_count(), PeerAccs::kMax) : 1;
    int last_planned = -1;
    for (int l = 0; l < run_layers_; ++l) {
        const int T = layer_tokens_[(size_t) l];
        if (!main_lead && T < 1024) continue;
        last_planned = l;
        const double each_d = (double) T * (double) K / (double) NE;
        const int64_t each = (int64_t) T * K / NE;
        const int owner_pc = use_mp ? tier_->peer_card_index(l) : 0;
        std::vector<int> ram;
        std::vector<int64_t> peer_home_rows((size_t) P, 0);
        int64_t main_rows = 0, peer_rows = 0;
        double main_bytes = 0.0;
        for (int e = NE - 1; e >= 0; --e) {
            const core::ExpertTier::Source src = tier_->locate(l, e);
            if (src.peer) {
                const int hc = use_mp ? tier_->home_card(l, e) : 0;
                const int pc = (hc >= 0 && hc < P) ? hc : 0;
                on_peer_[(size_t) l][(size_t) e] = (int8_t) pc;
                peer_home_rows[(size_t) pc] += each;
                peer_rows += each;
            } else if (src.pinned) {
                ram.push_back(e);
            } else {
                main_rows += each;
                if (!src.dev) main_bytes += (double) m_.pack().experts[(size_t) (tier_lo_ + l)].blob_bytes;
            }
        }
        if (use_mp) {
            std::vector<int> takes;
            plan_multi_peer_counts(l, T, (int) ram.size(), each_d, main_rows, main_bytes, peer_home_rows,
                                   /*use_main_lead=*/main_lead, /*use_peer_lead=*/true, takes);
            size_t off = 0;
            for (int c = 0; c < P && off < ram.size(); ++c) {
                const size_t k = std::min<size_t>((size_t) takes[(size_t) c], ram.size() - off);
                for (size_t i = 0; i < k; ++i) on_peer_[(size_t) l][(size_t) ram[off + i]] = (int8_t) c;
                off += k;
            }
            if (!mp_logged_ && (l == 0 || l == run_layers_ - 1)) {
                int main_ram = (int) (ram.size() - off);
                std::string dist = "main=" + std::to_string(main_ram);
                for (int c = 0; c < P; ++c) dist += " p" + std::to_string(c) + "=" + std::to_string(takes[(size_t) c]);
                basalt::log::info("basalt deepseek41",
                                  "5-GPU peer prefill layer %d (T=%d, ram=%zu, owner=p%d, split=%d, mode=%s, shared_act=%d, host_red=%d): %s",
                                  tier_lo_ + l, T, ram.size(), owner_pc, (int) tier_->peer_split().on(),
                                  main_lead ? "ahead" : "prestage", (int) mp_shared_act_, (int) mp_host_reduce_, dist.c_str());
            }
        } else {
            const int take = peer_count(l, std::vector<int64_t>(ram.size(), each), main_rows, main_bytes, peer_rows, T,
                                        /*use_lead=*/true);
            for (int i = 0; i < take; ++i) on_peer_[(size_t) l][(size_t) ram[(size_t) i]] = (int8_t) 0;
        }
    }
    if (last_planned >= 0) mp_logged_ = true;
}

bool PrefillFfnImpl::start_ahead() {
    const int nl = run_layers_;
    plan_peer();
    pf_idx_.assign((size_t) nl, std::vector<int32_t>((size_t) g_.n_expert, -1));
    pf_list_.assign((size_t) nl, {});
    pf_base_.assign((size_t) nl + 1, 0);
    for (int l = 0; l < nl; ++l) {
        for (int e = 0; e < g_.n_expert; ++e) {
            const core::ExpertTier::Source src = tier_->locate(l, e);
            if (src.dev || src.pinned || src.peer) continue;
            pf_idx_[(size_t) l][(size_t) e] = (int32_t) pf_list_[(size_t) l].size();
            pf_list_[(size_t) l].push_back(e);
        }
        pf_base_[(size_t) l + 1] = pf_base_[(size_t) l] + (int64_t) pf_list_[(size_t) l].size();
    }
    pf_on_ = false;
    const PromptHost& host = m_.prompt_host();
    ring_ = host.ring;
    ring_pieces_ = host.ring_pieces;
    if (pf_base_.back() > 0 && ring_pieces_ < kStageExperts) return false;
    if (!ahead_buffers()) return false;
    cudaStreamSynchronize(copy_);
    for (const auto& o : pf_out_) pf_events_.push_back(o.first);
    pf_out_.clear();
    pf_ready_ = 0;
    pf_released_ = 0;
    pf_failed_ = false;
    pf_stop_ = false;
    issued_ = consumed_ = 0;
    if (pf_base_.back() > 0) {
        pf_on_ = true;
        pf_th_ = std::thread([this] { prefetch_loop(run_layers_); });
    }
    prepare_peer(tier_lo_);
    return true;
}

void PrefillFfnImpl::release_done(bool wait_oldest) {
    int64_t upto = -1;
    while (!pf_out_.empty()) {
        const auto [ev, end] = pf_out_.front();
        if (wait_oldest) {
            cudaEventSynchronize(ev);
            wait_oldest = false;
        } else if (cudaEventQuery(ev) != cudaSuccess) {
            break;
        }
        upto = end;
        pf_events_.push_back(ev);
        pf_out_.pop_front();
    }
    if (upto < 0) return;
    std::lock_guard<std::mutex> lk(pf_mu_);
    pf_released_ = upto;
    pf_cv_.notify_all();
}

bool PrefillFfnImpl::wait_ready(int64_t seq, std::string& err) {
    for (;;) {
        release_done(false);
        {
            std::unique_lock<std::mutex> lk(pf_mu_);
            if (!pf_failed_ && pf_ready_ <= seq && pf_out_.empty())
                pf_cv_.wait(lk, [&] { return pf_ready_ > seq || pf_failed_; });
            if (pf_failed_) {
                err = "deepseek41: short read of an expert blob";
                return false;
            }
            if (pf_ready_ > seq) return true;
        }
        release_done(true);
    }
}

bool PrefillFfnImpl::ahead_buffers() {
    if (ahead_ready_) return true;
    const size_t E = (size_t) cap_ * g_.n_used;
    if (!tok_all_ && !dev(tok_all_, E * 4)) return false;
    for (Stage& b : dstage_) {
        if ((!b.blobs && !dev(b.blobs, slot_ * kStageExperts)) ||
            (!b.w_gu && !dev(b.w_gu, kStageExperts * sizeof(void*))) ||
            (!b.w_dn && !dev(b.w_dn, kStageExperts * sizeof(void*))) ||
            (!b.h_w_gu && !pin(b.h_w_gu, kStageExperts * sizeof(void*))) ||
            (!b.h_w_dn && !pin(b.h_w_dn, kStageExperts * sizeof(void*))) ||
            (!b.copied && cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming) != cudaSuccess) ||
            (!b.done && cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming) != cudaSuccess))
            return false;
    }
    ahead_ready_ = true;
    return true;
}

bool PrefillFfnImpl::issue_next(std::string& err) {
    const int G = (g_.n_expert + kStageExperts - 1) / kStageExperts;
    const int l = (int) (issued_ / G), g = (int) (issued_ % G);
    Stage& D = dstage_[issued_ % prefillp::kAheadSlots];
    const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + l)];
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
    const bool zero_copy = direct_weights(el, g_);
    int64_t last = -1;   // the group's last ring piece
    if (pf_on_)
        for (int q = 0; q < kStageExperts && g * kStageExperts + q < g_.n_expert; ++q)
            if (const int32_t i = pf_idx_[(size_t) l][(size_t) (g * kStageExperts + q)]; i >= 0) last = pf_base_[(size_t) l] + i;
    if (last >= 0 && !wait_ready(last, err)) return false;
    cudaEventSynchronize(D.copied);
    cudaStreamWaitEvent(copy_, D.done, 0);
    int nq = 0;
    for (int q = 0; q < kStageExperts; ++q) {
        const int e = g * kStageExperts + q;
        if (e >= g_.n_expert) break;
        nq = q + 1;
        if (on_peer_[(size_t) l][(size_t) e] >= 0) {
            D.h_w_gu[q] = nullptr;
            D.h_w_dn[q] = nullptr;
            continue;
        }
        uint8_t* dst = D.blobs + staged_stride(el) * (size_t) q;
        const core::ExpertTier::Source src = tier_->locate(l, e);
        if (src.dev && zero_copy) {
            D.h_w_gu[q] = src.dev;
            D.h_w_dn[q] = (const uint8_t*) src.dev + L.down_off;
        } else if (src.dev) {
            cudaMemcpyAsync(dst, src.dev, el.blob_bytes, cudaMemcpyDeviceToDevice, copy_);
            D.h_w_gu[q] = dst;
            D.h_w_dn[q] = dst + L.down_off;
        } else if (src.pinned) {
            cudaMemcpyAsync(dst, src.pinned, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
            D.h_w_gu[q] = dst;
            D.h_w_dn[q] = dst + L.down_off;
        } else {
            const int64_t seq = pf_base_[(size_t) l] + pf_idx_[(size_t) l][(size_t) e];
            cudaMemcpyAsync(dst, ring_ + (size_t) (seq % ring_pieces_) * slot_, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
            D.h_w_gu[q] = dst;
            D.h_w_dn[q] = dst + L.down_off;
        }
    }
    if (zero_copy && nq > 0) {
        cudaMemcpyAsync(D.w_gu, D.h_w_gu, (size_t) nq * sizeof(void*), cudaMemcpyHostToDevice, copy_);
        cudaMemcpyAsync(D.w_dn, D.h_w_dn, (size_t) nq * sizeof(void*), cudaMemcpyHostToDevice, copy_);
    }
    cudaEventRecord(D.copied, copy_);
    if (last >= 0) {
        cudaEvent_t ev = nullptr;
        if (!pf_events_.empty()) {
            ev = pf_events_.back();
            pf_events_.pop_back();
        } else if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            err = "deepseek41: cannot create a ring event";
            return false;
        }
        cudaEventRecord(ev, copy_);
        pf_out_.emplace_back(ev, last + 1);
    }
    ++issued_;
    return true;
}

// The routed experts of one layer for a long chunk: every group of experts is staged ahead of its products, across
// layer boundaries, so the bus copies overlap the attention and the products of the layers before. The second card
// computes its share beside them.
bool PrefillFfnImpl::routed_ahead(int il, int T, const float* x, const float* w, float* out, cudaStream_t st,
                                  std::string& err, cudaEvent_t input_ready) {
    namespace mmq = basalt::prefill::mmq;
    const int K = g_.n_used, NE = g_.n_expert;
    const int G = (NE + kStageExperts - 1) / kStageExperts;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
    if (L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
    const int buf = il & 1;
    int32_t* const map_h = h_map_[buf];
    int32_t* const tok_h = h_tok_[buf];
    std::vector<std::vector<int32_t>> by((size_t) NE);
    for (int e = 0; e < T * K; ++e) {
        if (h_ids_[e] < 0 || h_ids_[e] >= NE) {
            err = "deepseek41: router returned a bad expert id";
            return false;
        }
        by[(size_t) h_ids_[e]].push_back(e);
    }
    const int tl = il - tier_lo_;
    const std::vector<int8_t>& away = on_peer_[(size_t) tl];
    auto here = [&](int e) { return away[(size_t) e] >= 0 ? (int64_t) 0 : (int64_t) by[(size_t) e].size(); };
    int32_t tok_n = 0;
    std::vector<int64_t> start((size_t) NE + 1, 0);
    for (int e = 0; e < NE; ++e) {
        if (away[(size_t) e] < 0) {
            for (int32_t p : by[(size_t) e]) {
                map_h[(size_t) p] = tok_n;
                tok_h[tok_n++] = p / K;
            }
        }
        start[(size_t) e + 1] = (int64_t) tok_n;
    }
    struct MultiPeerGuard {
        std::vector<ActivePeer> peers;
        void* stream = nullptr;
        ~MultiPeerGuard() {
            for (const ActivePeer& ap : peers) {
                if (!ap.sh) continue;
                std::string ignored;
                if (ap.host_reduce) (void) ap.sh->join_host_reduce(ignored);
                else (void) ap.sh->join(stream, ignored);
            }
        }
    } mp_guard;
    mp_guard.stream = st;

    PeerAccs peer_accs;
    float* host_sum_dst = nullptr;
    bool used_shared_xq = false;
    void* const pre_ev = (void*) input_ready;

    if (multi_peer()) {
        const int P = std::min(tier_->peer_share_count(), PeerAccs::kMax);
        std::vector<std::vector<int>> orders((size_t) P);
        int n_active = 0;
        for (int c = 0; c < P; ++c) {
            orders[(size_t) c] = peer_order(tl, c);
            if (!orders[(size_t) c].empty()) ++n_active;
        }
        prefill::PeerShare::SharedAct sact;
        const prefill::PeerShare::SharedAct* sact_p = nullptr;
        if (n_active >= 2 && mp_shared_act_) {
            if (!broadcast_shared_act(il, T, buf, x, w, st, pre_ev, sact, err)) return false;
            sact_p = &sact;
            used_shared_xq = true;
        }
        const bool want_host_red = mp_host_reduce_ && n_active >= 2 && w != nullptr;
        int64_t at = (int64_t) tok_n;
        bool any_host_red = false;
        for (int c = 0; c < P; ++c) {
            if (orders[(size_t) c].empty()) continue;
            prefill::PeerShare* sh = tier_->peer_share_at(c);
            const float* acc_ptr = nullptr;
            bool used_hred = false;
            if (!start_peer_on(sh, il, T, x, w, by, orders[(size_t) c], at, at, map_h, acc_ptr, used_hred, st, err,
                               pre_ev, sact_p, want_host_red ? h_acc_[(size_t) c] : nullptr))
                return false;
            if (sact_p) mp_buf_used_[buf][c] = true;
            mp_guard.peers.push_back({c, sh, used_hred});
            if (used_hred) any_host_red = true;
            else if (acc_ptr && peer_accs.n < PeerAccs::kMax) peer_accs.ptr[peer_accs.n++] = acc_ptr;
        }
        if (any_host_red) host_sum_dst = rows_ + (size_t) at * (size_t) g_.n_embd;
    } else {
        const std::vector<int> peer = peer_order(tl, 0);
        int64_t end = 0;
        const float* peer_acc = nullptr;
        if (!peer.empty()) {
            if (!start_peer(il, T, x, w, by, peer, (int64_t) tok_n, end, map_h, peer_acc, st, err, pre_ev))
                return false;
            mp_guard.peers.push_back({0, active_share(tl), false});
            if (peer_acc) peer_accs.ptr[peer_accs.n++] = peer_acc;
        }
    }
    if (il + 1 - tier_lo_ < run_layers_) prepare_peer(il + 1);

    struct Range {
        int q0 = 0, q1 = 0;
        int64_t rows = 0, max_rows = 0;
        size_t bnd_off = 0;
    };
    std::vector<std::vector<Range>> granges((size_t) G);
    size_t bnd_total = 0;
    for (int g = 0; g < G; ++g) {
        const int e0 = g * kStageExperts, e1 = std::min(NE, e0 + kStageExperts);
        for (int q0 = e0; q0 < e1;) {
            if (here(q0) == 0) {
                ++q0;
                continue;
            }
            int q1 = q0, last = q0;
            int64_t rows = 0, max_rows = 0;
            while (q1 < e1 && (q1 == q0 || rows + here(q1) <= max_rows_)) {
                rows += here(q1);
                max_rows = std::max<int64_t>(max_rows, here(q1));
                if (here(q1) > 0) last = q1;
                ++q1;
            }
            q1 = last + 1;
            int32_t* const bnd_h = h_bnd_[buf] + bnd_total;
            for (int q = q0; q <= q1; ++q) bnd_h[q - q0] = (int32_t) (start[(size_t) q] - start[(size_t) q0]);
            granges[(size_t) g].push_back({q0, q1, rows, max_rows, bnd_total});
            bnd_total += (size_t) (q1 - q0 + 1);
            q0 = q1;
        }
    }
    if (tok_n > 0) cudaMemcpyAsync(tok_all_, tok_h, (size_t) tok_n * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(map_, map_h, (size_t) T * K * 4, cudaMemcpyHostToDevice, st);
    if (bnd_total > 0) cudaMemcpyAsync(bnd_all_, h_bnd_[buf], bnd_total * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(h_done_[buf], st);

    const bool zero_copy = direct_weights(el, g_);
    if (tok_n > 0) {
        if (used_shared_xq) cudaStreamWaitEvent(st, ev_xq_quant_, 0);
        else mmq::quantize(x, nullptr, xq_tok_, el.gu_type, g_.n_embd, g_.n_embd, T, st);
    }

    for (int g = 0; g < G; ++g) {
        while (issued_ <= consumed_)
            if (!issue_next(err)) return false;
        Stage& D = dstage_[consumed_ % prefillp::kAheadSlots];
        const int e0 = g * kStageExperts;
        cudaStreamWaitEvent(st, D.copied, 0);
        for (const Range& rg : granges[(size_t) g]) {
            const int q0 = rg.q0, q1 = rg.q1;
            const int64_t rows = rg.rows, max_rows = rg.max_rows;
            const int32_t* const bnd_d = bnd_all_ + rg.bnd_off;
            const int32_t* tk = tok_all_ + start[(size_t) q0];
            const int32_t* pr = ident_ + start[(size_t) q0];
            uint8_t* blobs = D.blobs + staged_stride(el) * (size_t) (q0 - e0);
            const void* const* w_gu = zero_copy ? (D.w_gu + (q0 - e0)) : nullptr;
            const void* const* w_dn = zero_copy ? (D.w_dn + (q0 - e0)) : nullptr;
            mmq::gather_q8(xq_tok_, T, tk, xq1_, rows, g_.n_embd, st);
            mmq::Product p;
            p.w = zero_copy ? nullptr : blobs;
            p.w_ptrs = w_gu;
            p.type = el.gu_type;
            p.w_rows = 2 * (int64_t) g_.n_ff_exp;
            p.w_cols = g_.n_embd;
            p.expert_bytes = staged_stride(el);
            p.n = q1 - q0;
            p.xq = xq1_;
            p.bounds = bnd_d;
            p.ids = ident_;
            p.total_rows = rows;
            p.max_rows = max_rows;
            p.dst = gu_;
            p.ld_dst = p.w_rows;
            ctx_.run(p, st);
            const mmq::ClampedTails tails = clamped_tails_of(el, w_gu, blobs, bnd_d, q1 - q0);
            mmq::swiglu_clamped_quantize(gu_, nullptr, xq2_, el.d_type, rows, g_.n_ff_exp, g_.clamp_exp[(size_t) il], st, &tails);
            mmq::Product d;
            d.w = zero_copy ? nullptr : (blobs + L.down_off);
            d.w_ptrs = w_dn;
            d.type = el.d_type;
            d.w_rows = g_.n_embd;
            d.w_cols = g_.n_ff_exp;
            d.expert_bytes = staged_stride(el);
            d.n = q1 - q0;
            d.xq = xq2_;
            d.bounds = bnd_d;
            d.ids = pr;
            d.total_rows = rows;
            d.max_rows = max_rows;
            d.dst = rows_;
            d.ld_dst = g_.n_embd;
            ctx_.run(d, st);
        }
        cudaEventRecord(D.done, st);
        ++consumed_;
        while (issued_ < std::min<int64_t>(consumed_ + prefillp::kAheadSlots, (int64_t) run_layers_ * G))
            if (!issue_next(err)) return false;
    }
    if (!mp_guard.peers.empty()) {
        std::vector<ActivePeer> joined;
        joined.swap(mp_guard.peers);
        if (!finish_host_reduce(joined, buf, T, host_sum_dst, st, peer_accs, err)) return false;
    }
    weighted_sum_tokens(rows_, map_, w, T, K, g_.n_embd, out, st, peer_accs);
    if (m_.cards() > 1 && il == tier_lo_ + run_layers_ - 1) {
        stop_prefetch();
        cudaStreamSynchronize(copy_);
    }
    return true;
}

void PrefillFfnImpl::stop_prefetch() {
    if (pf_th_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            pf_stop_ = true;
        }
        pf_cv_.notify_all();
        pf_th_.join();
    }
    pf_on_ = false;
}

void PrefillFfnImpl::prefetch_loop(int nl) {
    for (int l = 0; l < nl; ++l) {
        const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + l)];
        const std::vector<int>& list = pf_list_[(size_t) l];
        for (size_t i0 = 0; i0 < list.size();) {
            const int64_t s0 = pf_base_[(size_t) l] + (int64_t) i0;
            int64_t room = 0;
            {
                std::unique_lock<std::mutex> lk(pf_mu_);
                pf_cv_.wait(lk, [&] { return pf_stop_ || s0 < pf_released_ + ring_pieces_; });
                if (pf_stop_) return;
                room = pf_released_ + ring_pieces_ - s0;
            }
            const size_t i1 = std::min(list.size(), i0 + (size_t) room);
            auto at = [&](size_t i) { return ring_ + (size_t) ((pf_base_[(size_t) l] + (int64_t) i) % ring_pieces_) * slot_; };
            std::atomic<bool> ok{true};
            std::atomic<size_t> next{i0};
            auto worker = [&] {
                for (size_t i; (i = next.fetch_add(1)) < i1;) {
                    const uint64_t off = m_.pack().experts_range.offset + el.offset + (uint64_t) list[i] * el.blob_bytes;
                    if (!platform::pread_all(m_.experts_fd(), at(i), el.blob_bytes, off)) ok = false;
                }
            };
            std::vector<std::thread> th;
            for (int i = 1; i < std::min<int>(kReadThreads, (int) (i1 - i0)); ++i) th.emplace_back(worker);
            worker();
            for (std::thread& t : th) t.join();
            std::lock_guard<std::mutex> lk(pf_mu_);
            if (!ok) pf_failed_ = true;
            pf_ready_ = pf_base_[(size_t) l] + (int64_t) i1;
            pf_cv_.notify_all();
            i0 = i1;
        }
    }
}

}  // namespace basalt::models::deepseek41
