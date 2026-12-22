// src/platform/numa.cpp - see include/basalt/platform/numa.hpp.
#include "basalt/platform/numa.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>

#if defined(__linux__)
#include <fstream>
#include <linux/mempolicy.h>
#include <pthread.h>
#include <sched.h>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace basalt::platform {
namespace {

std::atomic<int> g_numa_shard{-1};   // -1 = unset (read env fallback once), 0 = off, 1 = on
std::atomic<int> g_bus_mode{-1};     // -1 = unset (read env fallback once), else DecodeBusMode

}  // namespace

std::vector<NumaNode> discover_numa_nodes(int max_nodes) {
    std::vector<NumaNode> out;
#if defined(__linux__)
    for (int nd = 0; nd < max_nodes; ++nd) {
        std::ifstream ifs("/sys/devices/system/node/node" + std::to_string(nd) + "/cpulist");
        if (!ifs) continue;
        std::string line;
        if (!std::getline(ifs, line) || line.empty()) continue;
        NumaNode node;
        node.node_id = nd;
        std::stringstream ss(line);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (tok.empty()) continue;
            const auto dash = tok.find('-');
            int a = 0, b = 0;
            if (dash == std::string::npos) {
                a = b = std::stoi(tok);
            } else {
                a = std::stoi(tok.substr(0, dash));
                b = std::stoi(tok.substr(dash + 1));
            }
            for (int c = a; c <= b; ++c) node.cpus.push_back(c);
        }
        if (!node.cpus.empty()) out.push_back(std::move(node));
    }
#else
    (void) max_nodes;
#endif
    return out;
}

void* alloc_numa_bound(size_t bytes, int node_id) {
#if defined(__linux__)
    if (bytes == 0 || node_id < 0 || node_id >= 64) return nullptr;
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;
#if defined(MADV_HUGEPAGE)
    (void) madvise(p, bytes, MADV_HUGEPAGE);
#endif
    unsigned long mask = 1ul << (unsigned) node_id;
    if (syscall(__NR_mbind, p, bytes, MPOL_BIND, &mask, 64ul, MPOL_MF_STRICT) != 0) {
        munmap(p, bytes);
        return nullptr;
    }
    return p;
#else
    (void) bytes;
    (void) node_id;
    return nullptr;
#endif
}

void free_numa_bound(void* ptr, size_t bytes) {
#if defined(__linux__)
    if (ptr != nullptr && bytes > 0) munmap(ptr, bytes);
#else
    (void) ptr;
    (void) bytes;
#endif
}

bool pin_current_thread_to_cpu(int cpu) {
#if defined(__linux__)
    if (cpu < 0 || cpu >= CPU_SETSIZE) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
#else
    (void) cpu;
    return false;
#endif
}

void set_numa_shard_enabled(bool enabled) {
    g_numa_shard.store(enabled ? 1 : 0, std::memory_order_release);
}

bool numa_shard_enabled() {
    int v = g_numa_shard.load(std::memory_order_acquire);
    if (v >= 0) return v != 0;
    const char* env = std::getenv("BASALT_NUMA_SHARD");
    const int parsed = (env && env[0] == '1') ? 1 : 0;
    int expected = -1;
    (void) g_numa_shard.compare_exchange_strong(expected, parsed, std::memory_order_acq_rel);
    return g_numa_shard.load(std::memory_order_acquire) != 0;
}

void set_decode_bus_mode(DecodeBusMode mode) {
    g_bus_mode.store((int) mode, std::memory_order_release);
}

DecodeBusMode decode_bus_mode() {
    int v = g_bus_mode.load(std::memory_order_acquire);
    if (v >= 0) return (DecodeBusMode) v;
    int parsed = (int) DecodeBusMode::Adaptive;
    if (const char* env = std::getenv("BASALT_BUS_MODE")) {
        if (std::strcmp(env, "cpu_only") == 0 || std::strcmp(env, "cpu-only") == 0)
            parsed = (int) DecodeBusMode::CpuOnly;
        else if (std::strcmp(env, "no_floor") == 0 || std::strcmp(env, "no-floor") == 0)
            parsed = (int) DecodeBusMode::NoFloor;
    }
    int expected = -1;
    (void) g_bus_mode.compare_exchange_strong(expected, parsed, std::memory_order_acq_rel);
    return (DecodeBusMode) g_bus_mode.load(std::memory_order_acquire);
}

}  // namespace basalt::platform
