# Basalt-Ampere-NUMA (`sm_86` + Multi-GPU Peer + Multi-Socket/NPS4 NUMA)

**Basalt-Ampere-NUMA** is an NVIDIA Ampere (`sm_86` — RTX 3090, RTX 3080, RTX A6000) and multi-NUMA server fork of [dunkman/Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere) (`ampere-sm86`, `v0.10.0-ampere.1`), built on [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) and upstream [Basalt](https://github.com/jesdga95/basalt).

It is engineered for **frontier 422B–552B mixture-of-experts (MoE) inference at up to 1M FP16 KV context** on multi-GPU Ampere + multi-socket/NPS4 AMD EPYC or Intel Xeon servers — eliminating both the Ampere FP8/MXFP4 Tensor-Core prefill bottleneck and the cross-socket NUMA memory-bandwidth wall during hybrid GPU+CPU decode, with **zero quality loss** (every kernel verified against FP64/FP32 parity suites and long-context needle retrieval).

> **Branch layout:** `Basalt-Ampere-NUMA` (default) is cleanly rebased onto `dunkman/Basalt-Ampere` (`ampere-sm86`, `v0.10.0-ampere.1`) with our atomic `sm_86` + 5-GPU + NUMA patch stack, 32 cherry-picked `sm_86`-compatible upstream `jesdga95/basalt` `main` optimizations and fixes (2026-12-22..23), and **4-peer per-layer parallel decode striping** across both DeepSeek-V4.1-Flash and Mistral 5 Flash. Every Basalt model family builds under `-DCMAKE_CUDA_ARCHITECTURES=86`.

---

## Verified Benchmarks (5× RTX 3090 24 GB + Dual EPYC 7532 NPS4)

**Reference rig:** Dual AMD EPYC 7532 (64 cores / 128 threads, 8 NUMA nodes in NPS4), 1 TiB (16× 64 GB) 16-channel DDR4-2666 ECC (~128 GiB/node), 5× NVIDIA GeForce RTX 3090 24 GB (`sm_86`, 120 GB total VRAM, 400 W primary / 350 W peers), CUDA 13.0, GCC 13.4, `--numa-shard --bus-mode cpu-only`.

### DeepSeek-V4.1-Flash 552B (MXFP4, 1M FP16 KV, DSpark `spec=6`, Vision)

| Workload | Context / Prompt | Prefill (`pp`) | Decode (`tg`) | Quality / Notes |
|---|---|---:|---:|---|
| Live `v0.10.0+sync` needle (`1K`) | 1,268 tok | 315 t/s | 38.2 t/s (`acc=80%`) | 4/4 needles PASS (`1K`–`78K`) |
| Live `v0.10.0+sync` needle (`8K`) | 9,830 tok | **1,294 t/s** (+2.7%) | **52.7 t/s** (+2.9%) | `0.0%` synchronous bus copy |
| Live `v0.10.0+sync` needle (`16K`) | 19,594 tok | **1,853 t/s** (+2.7%) | 70.1 t/s (`acc=100%`) | `183.5 GiB` 8-node NUMA built in `4.45 s` |
| Live 4-peer split sustained prose (cold / warm) | 509 gen tok | — | **67.3 / 72.4 t/s** (**+14.1% / +17.9%** vs `split=0`) | All 4 peer GPUs `61–65%` util (`0/0` stock clocks) |
| Live 4-peer split coding (512t, `spec=6`) | 512 gen tok | — | **105.9–110.5 t/s** (**+15.0%** vs `96.1` `split=0`) | `acc=85–86%`, `dl=4.5–5.0`, `0.0%` bus copy |
| Live `v0.10.0+sync` needle (`78K`) | 78,173 tok | **2,157–2,274 t/s** (`34.4–36.2 s`) | **78.8 t/s** (`acc=100%`, `dl=2.7`) | 4/4 needles PASS; **CPU pool up to `195.9 GB/s` on DDR4-2666** |
| Synthetic needle sweep (`166K`) | 166,483 tok | **2,377.2 t/s** (peak 8K: **2,814**) | 84.1 t/s (58 tok) | 5/5 needles PASS (`1K`–`166K`) |
| **Real diverse codebase (`16K`–`245K`)** | 245,940 tok | **1,892 t/s** avg (`2,220` @ 16K) | — | 251/261 active RAM experts |
| **Real multimodal session (`467K` -> `480K`)** | 467,050 tok + 51 images | **1,238 t/s** full prompt | **111.1 t/s sustained** | **2,500 generated tokens at ~480K FP16 KV** |

*Note on synthetic vs. real-world prefill & DRAM efficiency:* Repetitive synthetic filler routes through fewer unique RAM experts per chunk (~71/261) than diverse real-world codebases (~251/261); both are reported above. During decode, the 8-node `MPOL_BIND` NUMA shadow tier sustains **`195.9 GB/s`** across `512.8 GB` of AVX2 MXFP4 expert matvecs on 16-channel DDR4-2666 (~57% of theoretical raw DRAM peak) with **`0.0%`** synchronous PCIe bus copy stalls.

### Mistral 5 Flash 422B (MXFP4, `92×512`, MTP `spec=4`, 5-GPU Peer Offload)

| Workload | Context / Prompt | Prefill (`pp`) | Decode (`tg`) | Quality / Notes |
|---|---|---:|---:|---|
| Live `v0.10.0+sync` needle (`1K`) | 1,298 tok | 431 t/s | **46.7 t/s** (`acc=81%`, +2.6%) | 3/3 needles PASS (`1K`–`80K`) |
| Live `v0.10.0+sync` needle (`20K`) | 19,967 tok | 1,222 t/s | **46.4 t/s** (`acc=70%`) | `206.4 GiB` 8-node NUMA built in `2.95 s` |
| Live 4-peer `PeerDirect` needle (`80K`) | 79,641 tok | **1,339 t/s** (`59.5 s`, new best) | **48.7–51.3 t/s** (`20K`/`80K` needles) | 3/3 needles PASS; `2.94 s` NUMA build; `88.3%` GPU resident |
| Live 4-peer `PeerDirect` sustained prose | 512 gen tok | — | **43.6 t/s** (**+11.2%** vs `39.2` `split=0`) | All 4 peer GPUs `74–84%` util (`0/0` stock clocks) |
| Live 4-peer `PeerDirect` coding | 512 gen tok | — | **43.0–44.4 t/s** (`51.6` warm short) | Direct 4-peer P2P CUDA graphs + sparse `peer_return` |
| Synthetic needle sweep (`64K`) | 65,536 tok | **1,375.4 t/s** (+9.7%) | **43–49 t/s** | 3/3 needles PASS; 5-GPU RAM prefill offload |

---

## Architecture & Engineering Contributions

This fork adds 7 focused, reviewable engineering changes cleanly on top of `dunkman/Basalt-Ampere` (`v0.10.0-ampere.1`):

1. **Branchless 1-PRMT E4M3 -> FP16/BF16 Conversion (`sm_86`)**
   - Replaces scalar/branch FP8 unpack paths in `mx_mma.cuh` and `narrow_bf16.cuh` with single-instruction `PRMT` PTX conversions.
2. **142 TFLOP/s Zero-Spill FP16-Accum `moe_mxfp8` (MXFP8 & W4A8 MXFP4, `sm_86`)**
   - Unlocks MXFP4 (`w_mxfp4`) and MXFP8 Tensor-Core MoE prefill on Ampere using FP16-accumulated MMA (**2×** Ampere's 71 TFLOP/s FP32-accum MMA rate), zero register spills, and `fast_tanh` activation (`moe_mxfp8_test`: `max_h_mag = 2.87e-4`, `max_down_mag = 9.31e-4`, `non_finite = 0`).
3. **2-Part FP32-Exact FP16 Tensor-Core Sparse Indexer (`deepseek41`, `sm_80+`)**
   - Accelerates DeepSeek-V4.1's sparse attention indexer using Ampere FP16 Tensor Cores with 2-part FP32 reconstruction (`ds41_prefill_index_parity`: `0 / 24,576` selected index diffs, `rms_rel = 7.97e-8`).
4. **5-GPU Multi-Peer Prefill Fanout, Shared Activation Broadcast & Fused Host Reduction (`deepseek41` + `peer_share`)**
   - Extends `PeerShare` and DeepSeek's prefill scheduler to fan out RAM-resident MoE experts across up to 8 peer GPUs in parallel.
   - Broadcasts pre-quantized `q8_1` activations and routing weights once in pinned host memory (`PeerShare::SharedAct`) instead of redundant per-peer D2H copies.
   - Streams peer-reduced FP32 sums directly to pinned host memory (`PeerShare::Reduce::host_acc_dst`) and reduces across peers on a persistent host thread pool, eliminating main-GPU PCIe round-trips.
5. **Mistral 5 Flash 422B (`92×512`) + `sm_86` SDSA/GDP Kernels & 5-GPU Peer RAM Offload (`mistral5`)**
   - Adds Flash 422B model/profile/converter support (`92×512`, `SigmoidLogitBias`, per-layer peer placement, sliced staging for 24 GB VRAM cards).
   - Adds branchless `e4m3->bf16` SDSA attention (`0.00e+00` diff vs chunked reference), pre-widened `ldmatrix` FP16-TC indexer, and `cp.async`-pipelined `gdp_scan_prompt` (**`1,650 µs` vs `2,823 µs` = 1.71× speedup**, `1.55e-7` vs FP64).
   - Offloads RAM-resident prompt experts across all peer GPUs during prefill.
6. **Platform-Clean Multi-Node `MPOL_BIND` NUMA Shadow Tier & Native CLI Flags (`--numa-shard`, `--bus-mode`)**
   - Isolates all Linux NUMA discovery (`/sys/devices/system/node/node*/cpulist`), `mmap` + `MADV_HUGEPAGE` + `mbind(MPOL_BIND, MPOL_MF_STRICT)` node-bound allocation, and `pthread_setaffinity_np` worker pinning behind `include/basalt/platform/numa.hpp` and `src/platform/numa.cpp` (with clean non-Linux stubs and zero platform-boundary violations).
   - Builds an unpinned row-sharded MXFP4 shadow copy of the RAM expert tier replicated by row slice across NUMA nodes so each node's pinned AVX2 workers read strictly local DDR channels (eliminating cross-socket Infinity Fabric / UPI stalls during decode).
   - Adds first-class CLI/config flags via `data/flags.toml` (with `BASALT_NUMA_SHARD=1` and `BASALT_BUS_MODE` env-var compatibility):
     - `--numa-shard`: enable per-NUMA-node worker pinning and `MPOL_BIND` row-sharded MXFP4 shadow tier (off by default).
     - `--bus-mode adaptive|cpu-only|no-floor`: control decode-time synchronous PCIe offload for RAM-resident expert misses (`cpu-only` removes synchronous `fetch_rows` decode stalls while keeping async GPU promotions and prefill DMA active).
7. **Toolchain Portability (`CMakeLists.txt`)**
   - Adds a compile+assemble `CheckCXXSourceCompiles` probe for AVX-VNNI-INT8 (`vpdpbssd`) so Ubuntu 22.04 (`binutils 2.38`) builds cleanly with AVX2 fallback while newer toolchains (`binutils >= 2.40`) retain AVX-VNNI-INT8 automatically.
8. **Upstream `jesdga95/basalt` `sm_86`-Native Performance & Stability Sync (2026-12-22, 24 commits)**
   - **MXFP4 GPU decode:** double-buffered `cp.async.ca` + SMEM-staged `q8_1` + branchless `prmt.b32` `mx4_signed_pair` unpack (`mxfp4_cpasync.cuh`, `mxfp4_expert_staged.cuh`, plus empty-group staging fix).
   - **DeepSeek-V4.1-Flash decode & prefill:** grouped `cp.async` DSpark MoE (`839 GB/s` on RTX 3090) + fused Markov head (`3.28×` batched), fused `swiglu_clamped_q8_1`, compact `WindowPlan` + batched `argmax_rows`, fused `mqa_merge` Q8_1 + KV load pipelining, register-cached `q_path` + optimized indexer top-k, early pinned-RAM expert staging during next-layer attention (`#3100`), split hand-off pipeline race fix (`#3579`), and `</think>` reasoning parser fixes.
   - **Mistral 5 & core/serve:** one-launch prompt-chunk attention (`#3376`), bit-exact peer-card activation quantization (`#3333`), in-place one-row recurrent state (`#3324`), prompt-sort expert-ID elision, CPU expert pool atomic mode snapshot for late workers (extended to NUMA `mode 10`), loader mirrored-host reads, prompt-tail folding into the first decode window (`#3904`), and last-2s live decode tok/s reporting.
9. **4-Peer Per-Layer Parallel Decode Striping & Upstream Peer Balancing (2026-12-23)**
   - **Multi-peer `PeerSplit` + bandwidth-proportional balancing:** Integrates upstream `PeerSplit` (`#3412`), sparse `peer_return` (`0af19c0a8`), bandwidth-proportional main↔peer expert rank striping + zero-miss dynamic rebalancing (`be9745a14..fc80b0f02`), and the expert-arena zeroing race fix (`ad0ecae2c`).
   - **DeepSeek-V4.1-Flash 4-peer parallel decode & balanced 5-GPU prefill:** Enables `s.peer_split` on uniform-blob packs (`BASALT_PEER_SPLIT=0` toggle for A/B) and arms/raises/finishes all peer GPUs concurrently on every layer (`ops_kernels_routed.cpp`), raising peer GPU utilization from `19–26%` to **`61–65%`** (`+14.1%–17.9%` prose, `+15.0%` coding at stock clocks) while interleaving each peer's RAM prefill experts with its own zero-copy homes (`prefill_ffn_ahead.cpp`).
   - **Mistral 5 Flash 4-peer `PeerDirect`:** Extends `PeerLink` / `PeerDirect` from 2 peer cards up to 7 peers (`kernels.hpp`, `peer.cu`, `moe_ring.cu`, `peer_direct.cpp`) so all 4 peer RTX 3090s run direct card-to-card CUDA-graph chains on every layer (`74–84%` peer util, `+11.2%` warm prose, `1,339 pp/s` @ 80K), keeping MTP layer 36 strictly on GPU 0.
   - **Opt-in AVX2 column-major sparse `W_down` (`BASALT_NUMA_SPARSE_DOWN=1`):** Adds `mxfp4_permute_down_colmajor` and `mxfp4_256_sparse_down_rows` (`mxfp4_cpu_rows_test`: `max_rel=2.11e-06`, `bit_diff=0`, `0` leaked `zmm`), kept opt-in for `nt=1` non-speculative workloads while speculative `nt>1` verify keeps the faster dense INT8 NUMA shadow (`2.94 s` build).

---

## Verification & Parity Status

Verified on 5× RTX 3090 (`sm_86`, CUDA 13.0, GCC 13.4, Ubuntu 22.04) — **25/25 CUDA, multi-GPU, and CPU parity/stress suites + 165/165 Python serve tests PASS**:

| Check / Suite | Result |
|---|---|
| `moe_mxfp8_test` (`sm_86` FP16-accum MXFP8/W4A8) | **PASS** (`max_h_mag=2.87e-4`, `max_down_mag=9.31e-4`, `non_finite=0`) |
| `ampere_moe_fp4_test` (exhaustive FP4 decode & MoE) | **PASS** (all checks ok) |
| `ds41_dspark_parity` (grouped `cp.async` DSpark + fused Markov) | **PASS** (bitwise; `839 GB/s` 5×top-3 MoE on RTX 3090, `3.28×` batched Markov) |
| `ds41_attn_mqa_parity`, `ds41_attn_out_parity`, `ds41_q_path_parity`, `ds41_ops_parity`, `ds41_norm_parity`, `dense_ops_parity` | **PASS** (`swiglu_clamped_q8_1` bitwise, `wo_a` `832.5 GB/s`, `argmax_rows` `739.1 GB/s`) |
| `ds41_attn_index_parity`, `ds41_prefill_index_parity` & `prefill_plan_test` | **PASS** (`0 / 24,576` selected index diffs, `rms_rel=7.97e-8`) |
| `iq_multi_parity` & `native_expert_parity` (`--mxfp4`, `--gateless`, `--lead-peer`, `--cpu-synthetic q6_K/q8_0`) | **PASS** (`0` failures; `--lead-peer` `0 / 3,145,728` blocks differing vs GPU 0) |
| `mistral5_sdsa_parity`, `mistral5_kernels_parity` & `mistral5_peer_exchange_parity` | **PASS** (`gdp_scan_prompt` `1.55e-7`; `dual peer exchange` + `peer_return` 768/1024/3072 + 400-return stress: `0` bad rows/flags) |
| `tier_split_test`, `peer_balance_test`, `tier_policy_test` & `mxfp4_cpu_rows_test` | **PASS** (`sparse_down_avx2` `192x2048` `max_rel=2.11e-06`, `bit_diff=0`, `0` leaked `zmm`) |
| `peer_share_parity`, `expert_plan_cards_test` (5 cards) & `loader_test` | **PASS** (`reduced+zero_copy` `max rel=1.61e-7`, `stage_bufs=1/3/6` `max abs=0`) |
| `pool_native_test` (603 runs) & `pool_stress` (63 workers + host, 20 s) | **PASS** (`33,624` batches, `426,163` idle jobs, `0` races / mismatches) |
| `shipped_profiles_test`, `auto_plan_test` & `serve/tests` (`165` tests) | **PASS** |
| Repo hygiene (`gen.py --check`, `check_isa_isolation.py`, `check_stderr_logging.sh`, `check_cu_includes.sh`) | **PASS** (`0` leaked AVX-512 functions) |

---

## Quick Start (Build & Run on Ampere `sm_86` + NUMA)

### Build from source

Requires CUDA 13.0+, CMake 3.24+ (Ninja), and GCC 13+ on Linux (or VS 2022+ on Windows).

```sh
git clone https://github.com/matteoscalabrini/Basalt-Ampere-NUMA && cd Basalt-Ampere-NUMA
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13 \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DBASALT_MODELS="deepseek41;mistral5"   # or -DBASALT_MODELS=all
cmake --build build -j
```

### Run on a multi-GPU + multi-NUMA server

Pass `--numa-shard --bus-mode cpu-only` directly (or set `"numa-shard": true, "bus-mode": "cpu-only"` in `basalt_config.json`; legacy `BASALT_NUMA_SHARD=1` and `BASALT_BUS_MODE=cpu_only` environment variables are also honored):

```sh
# Example: DeepSeek-V4.1-Flash 552B MXFP4 on 5x RTX 3090 + 8-node NPS4 EPYC (1M FP16 KV)
bin/basalt serve \
  --model /path/to/DeepSeek-V4.1-Flash-1214-MXFP4.basalt \
  --gpu 0,1,2,3,4 --gpu-mode peer \
  --kv fp16 --max-context 1048576 \
  --spec 6 --vision dynamic \
  --numa-shard --bus-mode cpu-only \
  --port 8080
```

```sh
# Example: Mistral 5 Flash 422B MXFP4 on 5x RTX 3090 + 8-node NPS4 EPYC
bin/basalt serve \
  --model /path/to/Mistral-5-Flash-422B-MXFP4.basalt \
  --gpu 0,1,2,3,4 --gpu-mode peer \
  --kv fp8 --max-context 262144 \
  --numa-shard --bus-mode cpu-only \
  --port 8080
```

Single-GPU / single-socket workstations can omit `--numa-shard` and `--bus-mode` (both default to upstream behavior).

---

## Upstream `Basalt-Ampere` (`sm_86`) Overview

**Basalt-Ampere** is the community NVIDIA Ampere (`sm_86`) fork of [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) and upstream [Basalt](https://github.com/jesdga95/basalt). It supports **Qwen3.8-Flash-Next**, **DeepSeek-V4.1-Flash**, **Qwen3.8-27B**, **Qwen4-35B-A3B**, **Qwen3.6-35B-A3B**, **Hy4-flash**, **Inkling 2 Mini**, **ERNIE-5.5-Flash**, **Gemma 4**, **GLM-5.3-Flash**, **Mistral 5 Nano / Flash**, and **Muse Glimmer 1.5**, speaking both OpenAI and Anthropic APIs.

<p align="center"><img src="docs/img/frontend.gif" alt="The Basalt web UI while a reply streams" width="720"></p>

- Upstream Ampere (`sm_86`) fork: [dunkman/Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere)
- Ada (`sm_89`) fork: [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada)
- Upstream Basalt: [jesdga95/basalt](https://github.com/jesdga95/basalt) | [basaltllm.com](https://basaltllm.com) | [Discord](https://discord.gg/HMakYWw9G6)

### Single RTX 3090 (24 GB, `sm_86`) Reference Benchmark (Upstream `Basalt-Ampere`)

Measured standalone on a single NVIDIA RTX 3090 (24 GB) running **Qwen4-35B-A3B** (65K context, `--vision dynamic` enabled on Basalt-Ampere):

| Model Quant | Engine | Decode Avg | Think Decode | Prefill (1K / 23K) | 4-Stream Conc. | Vision | VRAM / RAM |
|---|---|---:|---:|---:|---:|---:|---|
| **UD-IQ3_XXS** | `llama.cpp` (MTP n2) | 151.5 t/s | 171.3 t/s | 4,609 / 4,666 t/s | — | 40/50 | 20.4 GB VRAM |
| **UD-IQ3_XXS** | **Basalt-Ampere (DFlash 2)** | **220.0 t/s (+45%)** | **369.1 t/s (2.15×)** | **5,726 / 6,112 t/s (+31%)** | **291.9 t/s** | **42/50** | **21.9 GB VRAM (100% VRAM)** |
| **UD-Q3_K_XL** | `llama.cpp` (MTP n2) | 153.8 t/s | 189.0 t/s | 4,709 / 3,838 t/s | — | 39/50 | 22.4 GB VRAM |
| **UD-Q3_K_XL** | **Basalt-Ampere (DFlash 2)** | **162.3 t/s (+6%)** | **253.8 t/s (+34%)** | **5,547 / 6,042 t/s (+57%)** | **235.5 t/s** | **42/50** | **23.6 GB VRAM + 0.9 GB RAM** |

### Supported Models

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) ([STQ](docs/models/qwen4-35b-a3b.md#community-stq-packs)) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [Mistral 5 Nano / Flash](docs/models/mistral5.md) | 1M | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) | [precision](docs/precision/mistral5.md) |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) | [precision](docs/precision/museglimmer.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |

## Documentation

- **About:** [what Basalt is and who makes it](docs/about.md).
- **Run:** [running](docs/running.md), [metrics for sizing](docs/metrics.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md), [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md), [documents](docs/configuration/documents.md), [diagnostics](docs/configuration/diagnostics.md), [platforms](docs/platforms.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [community runs](docs/community.md), [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).

## Credits

- **Basalt-Ampere-NUMA:** [Matteo Scalabrini](https://github.com/matteoscalabrini) — `sm_86` FP16-accum `moe_mxfp8`, 1-PRMT E4M3, 2-part FP32-exact DeepSeek sparse indexer, 5-GPU multi-peer prefill fanout & host reduction, Mistral 5 Flash 422B + SDSA/GDP optimizations, and platform-clean `MPOL_BIND` NUMA shadow tier.
- **Basalt-Ampere (`sm_86`):** [dunkman](https://github.com/dunkman) and contributors.
- **Basalt-Ada (`sm_89`):** [KurrynDev13](https://github.com/KurrynDev13), [BenjaminBilbro](https://github.com/BenjaminBilbro), [briancappello](https://github.com/briancappello), [dunkman](https://github.com/dunkman), [akodoreign](https://github.com/akodoreign), [damien1141](https://github.com/damien1141), [chenwenqing550-source](https://github.com/chenwenqing550-source), [yusrmuttaqien](https://github.com/yusrmuttaqien), [raph559](https://github.com/raph559), and [BrilZliaN](https://github.com/BrilZliaN).
- **Upstream Basalt:** [Jesús Gulfo (`jesdga95`)](https://github.com/jesdga95/basalt) and [contributors](https://github.com/jesdga95/basalt/graphs/contributors).
- **Third-party code & models:** [Strata](https://github.com/Niko1221/Strata) (MIT), [Infernix](https://github.com/Wallawalla47/Infernix) (Apache-2.0), [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), and [NInfer](https://github.com/Neroued/ninfer) (Apache-2.0); see [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).

## License

MIT, see [LICENSE](LICENSE).
