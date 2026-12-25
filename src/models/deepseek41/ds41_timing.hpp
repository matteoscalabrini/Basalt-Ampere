#pragma once
#include "basalt/log.hpp"
#include <chrono>
#include <cstdint>
#include <cstdlib>

namespace basalt::models::deepseek41 {

struct Ds41Timing {
    using Clock = std::chrono::steady_clock;
    bool enabled = false;
    uint64_t windows = 0;
    uint64_t tokens = 0;
    uint64_t layers = 0;
    uint64_t layers_cpu = 0;
    uint64_t layers_peer = 0;
    uint64_t layers_gpu0 = 0;
    uint64_t sum_uniq = 0;
    uint64_t sum_gpu0_exp = 0;
    uint64_t sum_peer_exp = 0;
    uint64_t sum_cpu_exp = 0;
    uint64_t sum_max_peer_card = 0;
    uint64_t pmove_syncs = 0;

    double us_setup = 0;
    double us_head_launch = 0;
    double us_arm_pump = 0;
    double us_peer_arm = 0;
    double us_await_ids = 0;
    double us_lookup_raise = 0;
    double us_gpu_launch = 0;
    double us_cpu_join = 0;
    double us_peer_finish = 0;
    double us_pump_tail = 0;
    double us_final_tail = 0;
    double us_lm_head = 0;
    double us_window_total = 0;

    Ds41Timing() {
        const char* e = std::getenv("BASALT_DS41_TIMING");
        enabled = (e != nullptr && e[0] == '1');
    }

    static Ds41Timing& get() {
        static Ds41Timing inst;
        return inst;
    }

    static double since_us(Clock::time_point t0) {
        return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
    }

    void maybe_report(bool force = false) {
        if (!enabled || windows == 0) return;
        if (!force && (windows % 100 != 0)) return;
        const double w = (double) windows;
        const double l = layers ? (double) layers : 1.0;
        basalt::log::info("basalt ds41-prof",
            "win=%llu avgT=%.2f total=%.2fms | setup=%.2f head_ln=%.2f arm_pump=%.2f arm=%.2f(pm=%llu) await_ids=%.2f lk_raise=%.2f gpu_ln=%.2f cpu_join=%.2f peer_fin=%.2f pump=%.2f ftail=%.2f lm_head=%.2f",
            (unsigned long long) windows, (double) tokens / w, us_window_total / (w * 1000.0),
            us_setup / (w * 1000.0), us_head_launch / (w * 1000.0), us_arm_pump / (w * 1000.0),
            us_peer_arm / (w * 1000.0), (unsigned long long) pmove_syncs,
            us_await_ids / (w * 1000.0), us_lookup_raise / (w * 1000.0), us_gpu_launch / (w * 1000.0),
            us_cpu_join / (w * 1000.0), us_peer_finish / (w * 1000.0), us_pump_tail / (w * 1000.0),
            us_final_tail / (w * 1000.0), us_lm_head / (w * 1000.0));
        basalt::log::info("basalt ds41-prof",
            "layers=%llu cpu_lyr=%.1f%% peer_lyr=%.1f%% gpu0_lyr=%.1f%% | exp/lyr: uniq=%.2f gpu0=%.2f peer=%.2f(max1c=%.2f) cpu=%.2f",
            (unsigned long long) layers, 100.0 * (double) layers_cpu / l, 100.0 * (double) layers_peer / l,
            100.0 * (double) layers_gpu0 / l, (double) sum_uniq / l, (double) sum_gpu0_exp / l,
            (double) sum_peer_exp / l, (double) sum_max_peer_card / l, (double) sum_cpu_exp / l);
    }

    ~Ds41Timing() { maybe_report(true); }
};

}  // namespace basalt::models::deepseek41
