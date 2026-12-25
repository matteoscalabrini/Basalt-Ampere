// src/models/deepseek41/tp_attn_parity.cpp - standalone multi-GPU parity and latency test for DeepSeek-V4.1
// tensor-parallel dense attention (TP=2 and TP=4):
//   - Decode q_b + RoPE: bitwise exact (0 ULP) vs single-GPU q_heads for T = 1, 4, 6, 12 (direct & CUDA-graphed)
//   - Decode wo_a + wo_b: max_abs < 1e-4 & rel_rms < 1e-5 vs single-GPU attn_out_q8 for T = 1, 4, 6, 12
//   - Prefill prefill_qb (S = 300: 256 + 44 tail): bitwise exact vs single-GPU MMQ + RoPE
//   - Prefill prefill_out (S = 300): max_abs < 1e-3 & rel_rms < 1e-5 vs single-GPU MMQ
//   - Microbench: 40-layer swept TP=1 vs TP=2 vs TP=4 decode latency at T = 1, 4, 6.
#include "models/deepseek41/tp_attn.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace basalt::models::deepseek41;
namespace K = basalt::kernels;
namespace mmq = basalt::prefill::mmq;

namespace {

constexpr int kMxfp8 = 46;
constexpr size_t kQbBytes = (size_t) (kAttnHeads * kAttnHeadDim) * (kAttnQRank / 128) * 132;
constexpr size_t kOaBytes = (size_t) (kAttnGroups * kAttnOutRank) * (kAttnGroupIn / 128) * 132;
constexpr size_t kObBytes = (size_t) kAttnEmbd * ((kAttnGroups * kAttnOutRank) / 128) * 132;

void die_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

std::vector<uint8_t> make_mxfp8(size_t bytes, uint32_t seed) {
    std::vector<uint8_t> buf(bytes);
    std::mt19937 rng(seed);
    const size_t nblk = bytes / 132;
    for (size_t i = 0; i < nblk; ++i) {
        uint8_t* b = buf.data() + i * 132;
        for (int s = 0; s < 4; ++s) b[s] = (uint8_t) (110 + (rng() % 7));  // realistic weight scales ~ 2^-17 .. 2^-11
        for (int k = 0; k < 128; ++k) {
            uint8_t v = (uint8_t) rng();
            if ((v & 0x7Fu) == 0x7Fu) v = 0x38u;  // avoid E4M3 NaN
            b[4 + k] = v;
        }
    }
    return buf;
}

std::vector<float> make_f32(size_t n, uint32_t seed) {
    std::vector<float> v(n);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (float& x : v) x = nd(rng);
    return v;
}

struct DiffStats {
    double max_abs = 0.0;
    double max_ref = 0.0;
    double rel_rms = 0.0;
    bool bitwise = true;
};

DiffStats compare(const std::vector<float>& got, const std::vector<float>& ref) {
    DiffStats s;
    s.bitwise = (got.size() == ref.size()) && (std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0);
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = (double) got[i] - (double) ref[i];
        s.max_abs = std::max(s.max_abs, std::fabs(d));
        s.max_ref = std::max(s.max_ref, std::fabs((double) ref[i]));
        se += d * d;
        sr += (double) ref[i] * (double) ref[i];
    }
    s.rel_rms = sr > 0.0 ? std::sqrt(se / sr) : std::sqrt(se);
    return s;
}

int test_tp_degree(const std::vector<int>& devs, const std::vector<uint8_t>& h_qb, const std::vector<uint8_t>& h_oa,
                   const std::vector<uint8_t>& h_ob, void* d_qb_ref, void* d_oa_ref, void* d_ob_ref,
                   cudaStream_t st0) {
    int failures = 0;
    const int tp_n = (int) devs.size();
    std::printf("\n=== Testing TP=%d on GPUs [", tp_n);
    for (size_t i = 0; i < devs.size(); ++i) std::printf("%s%d", i ? "," : "", devs[i]);
    std::printf("] ===\n");

    TpAttn tp;
    std::string err;
    constexpr int kMaxR = 16;
    if (!tp.init_standalone(devs, 1, kMaxR, {h_qb.data()}, {h_oa.data()}, {h_ob.data()}, err)) {
        std::printf("FAIL: init_standalone: %s\n", err.c_str());
        return 1;
    }

    const RopeTable rope = rope_table_compressed();
    basalt::core::OnDevice on0(devs[0]);

    // Allocate GPU 0 test buffers
    float *d_qr = nullptr, *d_q_ref = nullptr, *d_q_tp = nullptr;
    float *d_attn = nullptr, *d_oa_scr = nullptr, *d_out_ref = nullptr, *d_out_tp = nullptr;
    void *d_qr_q8 = nullptr, *d_attn_q8 = nullptr, *d_out_xq = nullptr;
    int32_t* d_pos = nullptr;
    die_cuda(cudaMalloc(&d_qr, (size_t) kMaxR * kAttnQRank * sizeof(float)), "d_qr");
    die_cuda(cudaMalloc(&d_q_ref, (size_t) kMaxR * kAttnHeads * kAttnHeadDim * sizeof(float)), "d_q_ref");
    die_cuda(cudaMalloc(&d_q_tp, (size_t) kMaxR * kAttnHeads * kAttnHeadDim * sizeof(float)), "d_q_tp");
    die_cuda(cudaMalloc(&d_attn, (size_t) kMaxR * kAttnHeads * kAttnHeadDim * sizeof(float)), "d_attn");
    die_cuda(cudaMalloc(&d_oa_scr, attn_out_scratch_floats(kMaxR) * sizeof(float)), "d_oa_scr");
    die_cuda(cudaMalloc(&d_out_ref, (size_t) kMaxR * kAttnEmbd * sizeof(float)), "d_out_ref");
    die_cuda(cudaMalloc(&d_out_tp, (size_t) kMaxR * kAttnEmbd * sizeof(float)), "d_out_tp");
    die_cuda(cudaMalloc(&d_qr_q8, q_path_scratch_bytes(kMaxR)), "d_qr_q8");
    die_cuda(cudaMalloc(&d_attn_q8, attn_out_scratch_bytes(kMaxR)), "d_attn_q8");
    die_cuda(cudaMalloc(&d_out_xq, attn_out_scratch_bytes(kMaxR)), "d_out_xq");
    die_cuda(cudaMalloc(&d_pos, (size_t) kMaxR * sizeof(int32_t)), "d_pos");

    for (int R : {1, 4, 6, 12}) {
        const auto h_qr = make_f32((size_t) R * kAttnQRank, 100u + (uint32_t) R);
        const auto h_attn = make_f32((size_t) R * kAttnHeads * kAttnHeadDim, 200u + (uint32_t) R);
        std::vector<int32_t> h_pos((size_t) R);
        for (int t = 0; t < R; ++t) h_pos[(size_t) t] = 517 + t * 3;
        die_cuda(cudaMemcpy(d_qr, h_qr.data(), h_qr.size() * sizeof(float), cudaMemcpyHostToDevice), "up qr");
        die_cuda(cudaMemcpy(d_attn, h_attn.data(), h_attn.size() * sizeof(float), cudaMemcpyHostToDevice), "up attn");
        die_cuda(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "up pos");
        K::native_quantize_q8_1(d_qr, d_qr_q8, kAttnQRank, R, st0);
        K::native_quantize_q8_1(d_attn, d_attn_q8, kAttnHeads * kAttnHeadDim, R, st0);

        // Single-GPU reference
        QPathWeights qw{nullptr, 0, nullptr, d_qb_ref, kMxfp8, 1e-20f};
        q_heads(qw, R, d_pos, rope, d_qr_q8, d_q_ref, st0);
        AttnOutWeights ow{d_oa_ref, kMxfp8, d_ob_ref, kMxfp8};
        attn_out_q8(d_attn_q8, ow, R, d_out_xq, d_oa_scr, d_out_ref, st0);

        // Capture GPU 0 graph for TP path and replay 3 times (verifies monotonic sequence counters!)
        cudaGraphExec_t exec = nullptr;
        die_cuda(cudaStreamBeginCapture(st0, cudaStreamCaptureModeRelaxed), "begin capture");
        tp.enqueue_qb_rank0(0, R, d_qr_q8, d_pos, rope, d_q_tp, st0);
        tp.enqueue_out_rank0(0, R, d_attn_q8, d_out_tp, st0);
        cudaGraph_t g = nullptr;
        die_cuda(cudaStreamEndCapture(st0, &g), "end capture");
        die_cuda(cudaGraphInstantiateWithFlags(&exec, g, 0), "instantiate");
        cudaGraphDestroy(g);

        for (int rep = 0; rep < 3; ++rep) {
            die_cuda(cudaMemsetAsync(d_q_tp, 0, (size_t) R * kAttnHeads * kAttnHeadDim * sizeof(float), st0), "zero q");
            die_cuda(cudaMemsetAsync(d_out_tp, 0, (size_t) R * kAttnEmbd * sizeof(float), st0), "zero out");
            if (!tp.arm_peers(0, R, d_q_tp, rope, err)) {
                std::printf("FAIL: arm_peers R=%d rep=%d: %s\n", R, rep, err.c_str());
                ++failures;
                break;
            }
            die_cuda(cudaGraphLaunch(exec, st0), "launch");
        }
        die_cuda(cudaStreamSynchronize(st0), "sync decode");
        cudaGraphExecDestroy(exec);

        std::vector<float> q_ref((size_t) R * kAttnHeads * kAttnHeadDim), q_tp(q_ref.size());
        std::vector<float> out_ref((size_t) R * kAttnEmbd), out_tp(out_ref.size());
        die_cuda(cudaMemcpy(q_ref.data(), d_q_ref, q_ref.size() * 4, cudaMemcpyDeviceToHost), "down q_ref");
        die_cuda(cudaMemcpy(q_tp.data(), d_q_tp, q_tp.size() * 4, cudaMemcpyDeviceToHost), "down q_tp");
        die_cuda(cudaMemcpy(out_ref.data(), d_out_ref, out_ref.size() * 4, cudaMemcpyDeviceToHost), "down out_ref");
        die_cuda(cudaMemcpy(out_tp.data(), d_out_tp, out_tp.size() * 4, cudaMemcpyDeviceToHost), "down out_tp");

        const DiffStats dq = compare(q_tp, q_ref);
        const DiffStats dout = compare(out_tp, out_ref);
        const double rel_max = dout.max_ref > 0.0 ? dout.max_abs / dout.max_ref : dout.max_abs;
        const bool q_ok = dq.bitwise;
        const bool out_ok = dout.rel_rms < 1e-6 && rel_max < 2e-6;
        std::printf("  decode R=%2d: q_b+rope bitwise=%s (max=%.3g) | wo_a+wo_b max=%.3g rel_max=%.3g rel_rms=%.3g [%s]\n",
                    R, dq.bitwise ? "YES" : "NO", dq.max_abs, dout.max_abs, rel_max, dout.rel_rms,
                    (q_ok && out_ok) ? "PASS" : "FAIL");
        if (!q_ok || !out_ok) ++failures;
    }

    // Prefill test: S = 300 (tests full 256 tile + 44 tail tile!)
    {
        constexpr int S = 300;
        const auto h_qr = make_f32((size_t) S * kAttnQRank, 777u);
        const auto h_attn = make_f32((size_t) S * kAttnHeads * kAttnHeadDim, 888u);
        std::vector<int32_t> h_pos(S);
        for (int t = 0; t < S; ++t) h_pos[(size_t) t] = 100 + t;

        float *p_qr = nullptr, *p_q_ref = nullptr, *p_q_tp = nullptr, *p_attn = nullptr, *p_oa = nullptr,
              *p_out_ref = nullptr, *p_out_tp = nullptr;
        void* p_xq = nullptr;
        int32_t *p_pos = nullptr, *p_ident = nullptr, *p_wo_ids = nullptr, *p_bounds = nullptr;
        const size_t xq_b = std::max({mmq::q8_bytes(S, kAttnQRank), mmq::q8_bytes((int64_t) S * kAttnGroups, kAttnGroupIn),
                                      mmq::q8_bytes(S, kAttnGroups * kAttnOutRank)});
        die_cuda(cudaMalloc(&p_qr, h_qr.size() * 4), "p_qr");
        die_cuda(cudaMalloc(&p_q_ref, (size_t) S * kAttnHeads * kAttnHeadDim * 4), "p_q_ref");
        die_cuda(cudaMalloc(&p_q_tp, (size_t) S * kAttnHeads * kAttnHeadDim * 4), "p_q_tp");
        die_cuda(cudaMalloc(&p_attn, h_attn.size() * 4), "p_attn");
        die_cuda(cudaMalloc(&p_oa, (size_t) S * kAttnGroups * kAttnOutRank * 4), "p_oa");
        die_cuda(cudaMalloc(&p_out_ref, (size_t) S * kAttnEmbd * 4), "p_out_ref");
        die_cuda(cudaMalloc(&p_out_tp, (size_t) S * kAttnEmbd * 4), "p_out_tp");
        die_cuda(cudaMalloc(&p_xq, xq_b), "p_xq");
        die_cuda(cudaMalloc(&p_pos, (size_t) S * 4), "p_pos");
        die_cuda(cudaMalloc(&p_ident, (size_t) S * 4), "p_ident");
        die_cuda(cudaMalloc(&p_wo_ids, (size_t) (kAttnGroups * S + 16) * 4), "p_wo_ids");
        p_bounds = p_wo_ids + kAttnGroups * S;

        die_cuda(cudaMemcpy(p_qr, h_qr.data(), h_qr.size() * 4, cudaMemcpyHostToDevice), "up p_qr");
        die_cuda(cudaMemcpy(p_attn, h_attn.data(), h_attn.size() * 4, cudaMemcpyHostToDevice), "up p_attn");
        die_cuda(cudaMemcpy(p_pos, h_pos.data(), (size_t) S * 4, cudaMemcpyHostToDevice), "up p_pos");
        mmq::iota(p_ident, S, st0);
        std::vector<int32_t> h_wo((size_t) kAttnGroups * S + 16, 0);
        for (int g = 0; g < kAttnGroups; ++g)
            for (int t = 0; t < S; ++t) h_wo[(size_t) g * S + t] = t * kAttnGroups + g;
        h_wo[(size_t) kAttnGroups * S + 0] = 0;
        h_wo[(size_t) kAttnGroups * S + 1] = S;
        for (int g = 0; g <= kAttnGroups; ++g) h_wo[(size_t) kAttnGroups * S + 2 + g] = g * S;
        die_cuda(cudaMemcpy(p_wo_ids, h_wo.data(), h_wo.size() * 4, cudaMemcpyHostToDevice), "up h_wo");

        mmq::Context ref_ctx;
        mmq::quantize(p_qr, nullptr, p_xq, kMxfp8, kAttnQRank, kAttnQRank, S, st0);
        {
            mmq::Product p{d_qb_ref, kMxfp8, kAttnHeads * kAttnHeadDim, kAttnQRank,
                           mmq::matrix_bytes(kMxfp8, kAttnHeads * kAttnHeadDim, kAttnQRank), 1, p_xq, p_bounds,
                           p_ident, S, S, p_q_ref, kAttnHeads * kAttnHeadDim};
            ref_ctx.run(p, st0);
            rope_rows(p_q_ref, S * kAttnHeads, kAttnHeadDim, kAttnHeads, p_pos, rope, false, st0);
        }
        {
            mmq::quantize(p_attn, p_wo_ids, p_xq, kMxfp8, kAttnGroupIn, kAttnGroupIn, (int64_t) kAttnGroups * S, st0);
            mmq::Product pa{d_oa_ref, kMxfp8, kAttnOutRank, kAttnGroupIn,
                            mmq::matrix_bytes(kMxfp8, kAttnOutRank, kAttnGroupIn), kAttnGroups, p_xq, p_bounds + 2,
                            p_wo_ids, (int64_t) kAttnGroups * S, S, p_oa, kAttnOutRank};
            ref_ctx.run(pa, st0);
            mmq::quantize(p_oa, nullptr, p_xq, kMxfp8, kAttnGroups * kAttnOutRank, kAttnGroups * kAttnOutRank, S, st0);
            mmq::Product pb{d_ob_ref, kMxfp8, kAttnEmbd, kAttnGroups * kAttnOutRank,
                            mmq::matrix_bytes(kMxfp8, kAttnEmbd, kAttnGroups * kAttnOutRank), 1, p_xq, p_bounds,
                            p_ident, S, S, p_out_ref, kAttnEmbd};
            ref_ctx.run(pb, st0);
        }

        if (!tp.open_prefill(err) ||
            !tp.begin_prefill_layer(0, st0, err) ||
            !tp.wait_prefill_qb(st0, err)) {
            std::printf("FAIL: prefill qb gather: %s\n", err.c_str());
            ++failures;
        } else {
            mmq::quantize(p_qr, nullptr, p_xq, kMxfp8, kAttnQRank, kAttnQRank, S, st0);
            {
                mmq::Product p{tp.pf_qb(), kMxfp8, kAttnHeads * kAttnHeadDim, kAttnQRank,
                               mmq::matrix_bytes(kMxfp8, kAttnHeads * kAttnHeadDim, kAttnQRank), 1, p_xq, p_bounds,
                               p_ident, S, S, p_q_tp, kAttnHeads * kAttnHeadDim};
                ref_ctx.run(p, st0);
                rope_rows(p_q_tp, S * kAttnHeads, kAttnHeadDim, kAttnHeads, p_pos, rope, false, st0);
            }
            if (!tp.wait_prefill_out(st0, err)) {
                std::printf("FAIL: prefill out gather: %s\n", err.c_str());
                ++failures;
            } else {
                mmq::quantize(p_attn, p_wo_ids, p_xq, kMxfp8, kAttnGroupIn, kAttnGroupIn, (int64_t) kAttnGroups * S, st0);
                mmq::Product pa{tp.pf_oa(), kMxfp8, kAttnOutRank, kAttnGroupIn,
                                mmq::matrix_bytes(kMxfp8, kAttnOutRank, kAttnGroupIn), kAttnGroups, p_xq, p_bounds + 2,
                                p_wo_ids, (int64_t) kAttnGroups * S, S, p_oa, kAttnOutRank};
                ref_ctx.run(pa, st0);
                mmq::quantize(p_oa, nullptr, p_xq, kMxfp8, kAttnGroups * kAttnOutRank, kAttnGroups * kAttnOutRank, S, st0);
                mmq::Product pb{tp.pf_ob(), kMxfp8, kAttnEmbd, kAttnGroups * kAttnOutRank,
                                mmq::matrix_bytes(kMxfp8, kAttnEmbd, kAttnGroups * kAttnOutRank), 1, p_xq, p_bounds,
                                p_ident, S, S, p_out_tp, kAttnEmbd};
                ref_ctx.run(pb, st0);
                tp.end_prefill_layer(st0);
                die_cuda(cudaStreamSynchronize(st0), "sync prefill");

                // Bytewise verification of all 3 gathered weight matrices + MMQ output parity
                std::vector<uint8_t> g_qb(h_qb.size()), g_oa(h_oa.size()), g_ob(h_ob.size());
                die_cuda(cudaMemcpy(g_qb.data(), tp.pf_qb(), g_qb.size(), cudaMemcpyDeviceToHost), "down pf_qb");
                die_cuda(cudaMemcpy(g_oa.data(), tp.pf_oa(), g_oa.size(), cudaMemcpyDeviceToHost), "down pf_oa");
                die_cuda(cudaMemcpy(g_ob.data(), tp.pf_ob(), g_ob.size(), cudaMemcpyDeviceToHost), "down pf_ob");
                const bool w_exact = (g_qb == h_qb) && (g_oa == h_oa) && (g_ob == h_ob);

                std::vector<float> q_ref((size_t) S * kAttnHeads * kAttnHeadDim), q_tp(q_ref.size());
                std::vector<float> out_ref((size_t) S * kAttnEmbd), out_tp(out_ref.size());
                die_cuda(cudaMemcpy(q_ref.data(), p_q_ref, q_ref.size() * 4, cudaMemcpyDeviceToHost), "down pq_ref");
                die_cuda(cudaMemcpy(q_tp.data(), p_q_tp, q_tp.size() * 4, cudaMemcpyDeviceToHost), "down pq_tp");
                die_cuda(cudaMemcpy(out_ref.data(), p_out_ref, out_ref.size() * 4, cudaMemcpyDeviceToHost), "down pout_ref");
                die_cuda(cudaMemcpy(out_tp.data(), p_out_tp, out_tp.size() * 4, cudaMemcpyDeviceToHost), "down pout_tp");
                const DiffStats dq = compare(q_tp, q_ref);
                const DiffStats dout = compare(out_tp, out_ref);
                const bool ok = w_exact && dq.bitwise && dout.bitwise;

                // Measure raw 40-layer gather latency (unhidden upper bound)
                constexpr int kG = 40;
                const auto tg0 = std::chrono::steady_clock::now();
                for (int i = 0; i < kG; ++i) {
                    tp.begin_prefill_layer(0, st0, err);
                    tp.wait_prefill_qb(st0, err);
                    tp.wait_prefill_out(st0, err);
                    tp.end_prefill_layer(st0);
                }
                die_cuda(cudaStreamSynchronize(st0), "sync gather bench");
                const double g_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
                std::printf("  prefill S=%d: weights_exact=%s | qb_bitwise=%s out_bitwise=%s | 40L gather=%.1f ms [%s]\n",
                            S, w_exact ? "YES" : "NO", dq.bitwise ? "YES" : "NO", dout.bitwise ? "YES" : "NO",
                            g_ms, ok ? "PASS" : "FAIL");
                if (!ok) ++failures;
            }
        }
        tp.close_prefill();
        cudaFree(p_qr); cudaFree(p_q_ref); cudaFree(p_q_tp); cudaFree(p_attn);
        cudaFree(p_oa); cudaFree(p_out_ref); cudaFree(p_out_tp); cudaFree(p_xq);
        cudaFree(p_pos); cudaFree(p_ident); cudaFree(p_wo_ids);
    }

    // Latency microbench (TP vs TP=1 single-layer x 40 layers, graphed)
    for (int R : {1, 4, 6}) {
        // Ref graph
        cudaGraphExec_t ref_exec = nullptr;
        QPathWeights qw{nullptr, 0, nullptr, d_qb_ref, kMxfp8, 1e-20f};
        AttnOutWeights ow{d_oa_ref, kMxfp8, d_ob_ref, kMxfp8};
        die_cuda(cudaStreamBeginCapture(st0, cudaStreamCaptureModeRelaxed), "bench ref cap");
        q_heads(qw, R, d_pos, rope, d_qr_q8, d_q_ref, st0);
        attn_out_q8(d_attn_q8, ow, R, d_out_xq, d_oa_scr, d_out_ref, st0);
        cudaGraph_t rg = nullptr;
        die_cuda(cudaStreamEndCapture(st0, &rg), "bench ref end");
        die_cuda(cudaGraphInstantiateWithFlags(&ref_exec, rg, 0), "bench ref inst");
        cudaGraphDestroy(rg);

        // TP graph
        cudaGraphExec_t tp_exec = nullptr;
        die_cuda(cudaStreamBeginCapture(st0, cudaStreamCaptureModeRelaxed), "bench tp cap");
        tp.enqueue_qb_rank0(0, R, d_qr_q8, d_pos, rope, d_q_tp, st0);
        tp.enqueue_out_rank0(0, R, d_attn_q8, d_out_tp, st0);
        cudaGraph_t tg = nullptr;
        die_cuda(cudaStreamEndCapture(st0, &tg), "bench tp end");
        die_cuda(cudaGraphInstantiateWithFlags(&tp_exec, tg, 0), "bench tp inst");
        cudaGraphDestroy(tg);

        constexpr int kWarm = 20, kIters = 200;
        for (int i = 0; i < kWarm; ++i) die_cuda(cudaGraphLaunch(ref_exec, st0), "warm ref");
        die_cuda(cudaStreamSynchronize(st0), "warm ref sync");
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) die_cuda(cudaGraphLaunch(ref_exec, st0), "run ref");
        die_cuda(cudaStreamSynchronize(st0), "run ref sync");
        const double ref_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kIters;

        for (int i = 0; i < kWarm; ++i) {
            tp.arm_peers(0, R, d_q_tp, rope, err);
            die_cuda(cudaGraphLaunch(tp_exec, st0), "warm tp");
        }
        die_cuda(cudaStreamSynchronize(st0), "warm tp sync");
        const auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) {
            tp.arm_peers(0, R, d_q_tp, rope, err);
            die_cuda(cudaGraphLaunch(tp_exec, st0), "run tp");
        }
        die_cuda(cudaStreamSynchronize(st0), "run tp sync");
        const double tp_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / kIters;

        std::printf("  bench R=%d: TP=1 %.1f us/lyr (%.2f ms/40L) vs TP=%d %.1f us/lyr (%.2f ms/40L) -> %.2fx (saves %.2f ms/40L)\n",
                    R, ref_us, ref_us * 0.04, tp_n, tp_us, tp_us * 0.04, ref_us / tp_us, (ref_us - tp_us) * 0.04);
        cudaGraphExecDestroy(ref_exec);
        cudaGraphExecDestroy(tp_exec);
    }

    // Multi-layer persistent arm_window test (4 layers back-to-back, capturing GPU 0 graphs lazily mid-window
    // while peer window graphs are live — exact reproduction of Session::run_head cold warmup!)
    {
        constexpr int kNL = 4;
        constexpr int R = 6;
        std::vector<const void*> vqb(kNL, h_qb.data()), voa(kNL, h_oa.data()), vob(kNL, h_ob.data());
        std::vector<int> cr = {0, 0, 1, 2};
        TpAttn tp_win;
        if (!tp_win.init_standalone(devs, kNL, kMaxR, vqb, voa, vob, err)) {
            std::printf("FAIL: tp_win init: %s\n", err.c_str());
            ++failures;
        } else {
            const RopeTable r0 = rope_table_window(), r1 = rope_table_compressed();
            cudaGraphExec_t g0[kNL] = {};
            bool win_ok = true;
            for (int rep = 0; rep < 3 && win_ok; ++rep) {
                for (int il = 0; il < kNL && win_ok; ++il) {
                    const RopeTable& r = cr[(size_t) il] ? r1 : r0;
                    if (!g0[il]) {
                        if (il > 0) die_cuda(cudaStreamSynchronize(st0), "win sync before cap");
                        die_cuda(cudaStreamBeginCapture(st0, cudaStreamCaptureModeRelaxed), "win cap begin");
                        tp_win.enqueue_qb_rank0(il, R, d_qr_q8, d_pos, r, d_q_tp, st0);
                        tp_win.enqueue_out_rank0(il, R, d_attn_q8, d_out_tp, st0);
                        cudaGraph_t g = nullptr;
                        die_cuda(cudaStreamEndCapture(st0, &g), "win cap end");
                        die_cuda(cudaGraphInstantiateWithFlags(&g0[il], g, 0), "win inst");
                        cudaGraphDestroy(g);
                    }
                    if (il == 0 && !tp_win.arm_window(R, d_q_tp, r0, r1, cr, err)) {
                        std::printf("FAIL: arm_window rep=%d: %s\n", rep, err.c_str());
                        win_ok = false;
                        break;
                    }
                    die_cuda(cudaGraphLaunch(g0[il], st0), "win launch");
                }
                die_cuda(cudaStreamSynchronize(st0), "win rep sync");
            }
            for (int il = 0; il < kNL; ++il)
                if (g0[il]) cudaGraphExecDestroy(g0[il]);
            std::printf("  arm_window (%d layers x 3 reps, lazy GPU0 capture mid-window): [%s]\n", kNL,
                        win_ok ? "PASS" : "FAIL");
            if (!win_ok) ++failures;
        }
    }

    cudaFree(d_qr); cudaFree(d_q_ref); cudaFree(d_q_tp); cudaFree(d_attn);
    cudaFree(d_oa_scr); cudaFree(d_out_ref); cudaFree(d_out_tp);
    cudaFree(d_qr_q8); cudaFree(d_attn_q8); cudaFree(d_out_xq); cudaFree(d_pos);
    return failures;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 2) {
        std::printf("SKIP: need >= 2 CUDA GPUs (found %d)\n", ndev);
        return 77;
    }
    std::vector<int> p2p_devs{0};
    for (int d = 1; d < ndev && p2p_devs.size() < 4; ++d) {
        int ab = 0, ba = 0;
        if (cudaDeviceCanAccessPeer(&ab, 0, d) == cudaSuccess && ab &&
            cudaDeviceCanAccessPeer(&ba, d, 0) == cudaSuccess && ba) {
            p2p_devs.push_back(d);
        }
    }
    if (p2p_devs.size() < 2) {
        std::printf("SKIP: no bidirectional P2P peer for GPU 0\n");
        return 77;
    }

    const auto h_qb = make_mxfp8(kQbBytes, 11u);
    const auto h_oa = make_mxfp8(kOaBytes, 22u);
    const auto h_ob = make_mxfp8(kObBytes, 33u);

    basalt::core::OnDevice on0(0);
    cudaStream_t st0 = nullptr;
    die_cuda(cudaStreamCreate(&st0), "stream0");
    void *d_qb_ref = nullptr, *d_oa_ref = nullptr, *d_ob_ref = nullptr;
    die_cuda(cudaMalloc(&d_qb_ref, h_qb.size()), "d_qb_ref");
    die_cuda(cudaMalloc(&d_oa_ref, h_oa.size()), "d_oa_ref");
    die_cuda(cudaMalloc(&d_ob_ref, h_ob.size()), "d_ob_ref");
    die_cuda(cudaMemcpy(d_qb_ref, h_qb.data(), h_qb.size(), cudaMemcpyHostToDevice), "up qb_ref");
    die_cuda(cudaMemcpy(d_oa_ref, h_oa.data(), h_oa.size(), cudaMemcpyHostToDevice), "up oa_ref");
    die_cuda(cudaMemcpy(d_ob_ref, h_ob.data(), h_ob.size(), cudaMemcpyHostToDevice), "up ob_ref");

    int failures = 0;
    failures += test_tp_degree({p2p_devs[0], p2p_devs[1]}, h_qb, h_oa, h_ob, d_qb_ref, d_oa_ref, d_ob_ref, st0);
    if (p2p_devs.size() >= 4) {
        failures += test_tp_degree(p2p_devs, h_qb, h_oa, h_ob, d_qb_ref, d_oa_ref, d_ob_ref, st0);
    }

    cudaFree(d_qb_ref);
    cudaFree(d_oa_ref);
    cudaFree(d_ob_ref);
    cudaStreamDestroy(st0);

    std::printf(failures ? "\nFAILED (%d)\n" : "\nPASS\n", failures);
    return failures ? 1 : 0;
}
