// include/basalt/platform/numa.hpp - NUMA topology discovery, node-bound memory allocation, and runtime NUMA/bus policy.
//
// Keeps Linux-specific sysfs/mbind/pthread calls behind the platform boundary so engine code in src/core and
// src/kernels/cpu stays platform-neutral and compiles cleanly on Linux, Windows, and macOS.
#pragma once

#include <cstddef>
#include <vector>

namespace basalt::platform {

/// One NUMA memory node and the logical CPU indices belonging to it.
struct NumaNode {
    int node_id = -1;
    std::vector<int> cpus;
};

/// Discovers online NUMA nodes (up to `max_nodes`) and their CPU lists. Empty on platforms without NUMA support.
std::vector<NumaNode> discover_numa_nodes(int max_nodes);

/// Allocates `bytes` of anonymous memory bound strictly to NUMA `node_id` (MPOL_BIND + transparent huge pages).
/// Returns nullptr on failure or on platforms without NUMA binding support.
void* alloc_numa_bound(size_t bytes, int node_id);

/// Releases memory obtained from `alloc_numa_bound`. Safe with nullptr.
void free_numa_bound(void* ptr, size_t bytes);

/// Pins the calling thread to a single logical CPU index. Returns true on success.
bool pin_current_thread_to_cpu(int cpu);

/// Decode-time synchronous PCIe miss offload policy for RAM-resident experts.
enum class DecodeBusMode : int {
    Adaptive = 0,   ///< default adaptive PCIe/CPU split
    CpuOnly = 1,    ///< route all decode RAM misses to CPU (no synchronous PCIe fetch_rows stalls)
    NoFloor = 2,    ///< allow adaptive split to drop to 0% PCIe when CPU is faster than PCIe
};

/// Sets/queries whether NUMA row-sharded MXFP4 CPU offload is enabled (--numa-shard or BASALT_NUMA_SHARD=1).
void set_numa_shard_enabled(bool enabled);
bool numa_shard_enabled();

/// Sets/queries the decode-time synchronous PCIe miss offload policy (--bus-mode or BASALT_BUS_MODE).
void set_decode_bus_mode(DecodeBusMode mode);
DecodeBusMode decode_bus_mode();

}  // namespace basalt::platform
