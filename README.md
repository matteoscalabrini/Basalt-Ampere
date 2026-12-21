<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-ada-lockup-dark.png"><img src="assets/basalt-ada-lockup-light.png" alt="Basalt-Ada" width="460"></picture></p>

**Basalt-Ada** is the NVIDIA Ada Lovelace (`sm_89`) fork of [Basalt](https://github.com/jesdga95/basalt), rebased on upstream v0.9.0 development sources. It is a local inference engine for large language models: **Qwen3.8-Flash-Next**, **DeepSeek-V4.1-Flash**, **Qwen3.8-27B**, **Qwen4-35B-A3B**, **Qwen3.6-35B-A3B**, **Hy4-flash**, **Inkling 2 Mini**, **ERNIE-5.5-Flash**, **Gemma 4**, **GLM-5.3-Flash** and **Mistral 5 Nano**. It runs on an NVIDIA Ada Lovelace GPU (`sm_89`, RTX 40-series) on Linux and Windows x64, with what does not fit in VRAM (the experts of a mixture-of-experts model) in system RAM, and optionally on more GPUs (including `-DPEER_AMPERE=ON` for `sm_86` peer expert tiers). The server speaks the OpenAI and Anthropic APIs.

<p align="center"><img src="docs/img/frontend.gif" alt="The Basalt-Ada web UI while a reply streams" width="720"></p>

Fork issues and pull requests: [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada). Upstream project: [basaltllm.com](https://basaltllm.com) and [Discord](https://discord.gg/HMakYWw9G6).

<p align="center">
  <a href="https://github.com/sponsors/KurrynDev13"><img src="assets/donate/github.svg" height="44" alt="Sponsor on GitHub"></a>
  <a href="https://ko-fi.com/kurryndev13"><img src="assets/donate/kofi.svg" height="44" alt="Support on Ko-fi"></a>
  <a href="https://paypal.me/RhymnoOrioque"><img src="assets/donate/paypal.svg" height="44" alt="Donate on PayPal"></a>
</p>

## Ampere (`sm_86`) & Multi-Socket NUMA Optimizations (This Fork)

This fork of [AndreasFdev/Basalt-Ampere](https://github.com/AndreasFdev/Basalt-Ampere) (downstream of [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) v0.9.0 and [Basalt](https://github.com/jesdga95/basalt)) adds targeted Ampere (`sm_86`, RTX 3090 / A6000), multi-GPU, and multi-socket EPYC/Xeon NUMA optimizations, plus **Mistral 5 Flash 422B** (`NemoChonk-Flash-422B-A24B-Preview`) support:

1. **`142 TFLOP/s` zero-spill `sm_86` MXFP8/W4A8 prefill (`src/prefill/moe_mxfp8.cu`):**
   - Replaces GeForce-throttled `71 TFLOP/s` FP32-accum MMA with per-32-block **`142 TFLOP/s` FP16-accum `mma.sync.m16n8k16.f16`** + FP32 outer accumulation using exact branchless `E4M3 * 2^-8` / `E4M3 * 2^-2` and single-`__byte_perm` `E2M1 * 2^+3` conversions (`0` spills, `rel_l2 = 3.1e-4` vs FP64) plus `tanh.approx.f32` in the ReLU² epilogue.
   - Cuts standalone 8k-chunk `moe_mxfp8` prefill on RTX 3090 by **1.98x** (`14.01 s -> 7.06 s`, `~70 TFLOP/s` dense) and accelerates both DeepSeek-V4.1-Flash (`1,544 pp/s` at 16k) and Mistral 5 Flash.
2. **Branchless `PRMT` E4M3 conversion on `< sm_89` (`src/kernels/cuda/mx_mma.cuh`, `include/basalt/kernels/narrow_bf16.cuh`):**
   - Single-`__byte_perm` branchless `e4m3_half_sw` (`0/256` bit mismatches vs IEEE FP16) and 2-`__byte_perm` `e4m3_to_bf16_sw` (`0/256` mismatches), cutting 40-layer `native_mxfp8_mmvq` decode time by **22.8%** (`16.82 ms -> 13.70 ms/step`).
3. **Opt-in NUMA row-sharded MXFP4 CPU tier + decode bus mode (`src/kernels/cpu/pool.cpp`, `src/core/expert_tier_*.cpp`):**
   - **`BASALT_NUMA_SHARD=1`**: pins CPU pool workers 1:1 to physical cores per Linux NUMA node (up to 8 nodes, e.g. dual EPYC NPS4), builds an unpinned `MPOL_BIND` row-sharded MXFP4 CPU shadow copy at load (keeping the CUDA-pinned RAM tier contiguous for PCIe DMA), supports both **SwiGLU** (DeepSeek) and **gateless ReLU²** (Mistral 5 Flash) experts plus in-flight parallel dirty-slot sync across all workers (**bit-exact `0` diffs vs `mode_ = 8`**, jumping single-miss CPU throughput from `44.5 GB/s -> 193-229 GB/s` and local DRAM from `13.8% -> 88.3%`).
   - **`BASALT_BUS_MODE=cpu_only`** (or `no_floor`): bypasses synchronous PCIe `fetch_rows()` stalls during decode when a multi-socket NUMA CPU computes RAM misses faster (`0.10-0.18 ms/layer`) than PCIe transfer (`0.78-1.56 ms`), while keeping asynchronous GPU LRU promotions and prefill DMA active.
4. **Mistral 5 Flash 422B (`PR #3503`) + `sm_86` `cp.async` `gdp_scan_prompt` + `sm_86` SDSA kernels + 5-GPU peer RAM prefill offload (`src/models/mistral5/`):**
   - Ports upstream PR `#3503` (Mistral 5 Flash 422B checkpoint converter, `92x512` profile, MTP draft vocab, `peer_layers` isolation for main-resident MTP).
   - Ports `gdp_scan_prompt` to `sm_80..89` via a 4-stage `cp.async.ca.shared.global` ring + `gdp_gram` (**1.98x** faster DeltaProduct prompt scan, `7.5e-9` parity).
   - Optimizes `sm_86` SDSA attention & sparse indexer (`sdsa_attend.cuh`, `sdsa.cu`): replaces scalar FP8->FP16->FP32->BF16 widening with branchless `e4m3x2_bf16x2` and pre-widens key tiles once into shared memory for canonical `ldmatrix.x2` + `mma_f16_k16` (`STACK:0 LOCAL:0`, `max_abs = 2.06e-7` vs fp64), lifting 64k prefill by **+9.7%** (`1,254 -> 1,375 pp/s`).
   - Adds double-buffered sliced streaming fallback for 24 GiB cards (avoiding 11.2 GiB 2-layer staging OOM -> 16-tok decode fallback), plus **multi-GPU peer RAM prefill offload**: probes each peer GPU's H2D PCIe bandwidth at startup (`x16` vs `x8`), partitions every layer's RAM experts across non-resident peer GPUs via per-peer async ring buffers (`3x8` experts/peer), and keeps GPU 0 dense-only — lifting Mistral 5 Flash prefill **7.31x** (`193.9 -> 1,417.9 pp/s`).
5. **DeepSeek-V4.1-Flash `sm_80+` 2-part FP32-exact FP16 Tensor-Core sparse indexer (`src/models/deepseek41/kernels/attn_index*.{cu,cuh}`):**
   - Replaces scalar FMA FP16 sparse indexer scoring on `sm_80+` with a 2-part scaled FP16 Tensor-Core kernel (`q_hi = fp16(q)`, `q_lo = fp16((q - q_hi) * 2048)` on `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`, 2-stage `cp.async.cg`, `ldmatrix.x2`, `STACK:0 LOCAL:0`) for both decode (`indexer_rank`) and prefill (`indexer_select_batch`, including compact Level-2), achieving **`rms_rel = 2.75e-7`** vs FP64 with **`0`** mismatched top-k IDs and cutting 131k-context attention bloat by **4.8x** (`+1,142 ms -> +237 ms` per 8k chunk).
6. **DeepSeek-V4.1-Flash 5-GPU multi-peer prefill fanout + shared activation broadcast + fused host reduction (`include/basalt/{core/expert_tier,prefill/peer_share}.hpp`, `src/{core/expert_tier,prefill/peer_share}.cpp`, `src/models/deepseek41/prefill_ffn*`):**
   - Extends DeepSeek prompt FFN from single-peer offload to all available peer GPUs simultaneously using an `x16`/`x8`-aware min-max makespan planner over active RAM experts, interleaves each owner peer's RAM experts with its zero-copy resident homes, broadcasts `q8_1` activations + router weights once (`1x` quantize + `1x` D2H shared across all peers), fuses all peer partial `[T, n_embd]` reductions on a 16-thread host pool (`1x` H2D return to GPU 0), and caches the pinned portable host pool across prompts — cutting 8k-chunk FFN time by **1.84x** (`2,526 ms -> 1,371 ms`) and lifting end-to-end DeepSeek prefill to **`2,377 pp/s`** at 166k (`2,814 pp/s` peak 8k chunk).
7. **Ubuntu 22.04 (`binutils 2.38`) build compatibility (`CMakeLists.txt`, `src/kernels/cpu/nvfp4_avx2_vnni.cpp`):**
   - Guards `-mavxvnniint8` (`vpdpbssd`) so source builds succeed cleanly on Ubuntu 22.04 with GCC 13 + CUDA 13.

### Build & Run Example (RTX 3090 `sm_86` + Multi-Socket NUMA)

```sh
cmake -B build -G Ninja \
  -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13 \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS="deepseek41;mistral5"
cmake --build build --target basalt -j

# DeepSeek-V4.1-Flash-1214 (552B) on 5x RTX 3090 + dual EPYC 7532 NPS4 (1 TiB DDR4)
BASALT_NUMA_SHARD=1 BASALT_BUS_MODE=cpu_only numactl --interleave=all ./bin/basalt serve DeepSeek-V4.1-Flash-1214-01.basalt \
  --gpu all --gpu-mode peer --max-context 1048576 --kv fp16 --ple-io ram --spec 6 --draft-experts 64 --vision dynamic

# Mistral-5-Flash-422B (NemoChonk-Flash-422B-A24B-Preview) on the same unified binary
BASALT_NUMA_SHARD=1 BASALT_BUS_MODE=cpu_only numactl --interleave=all ./bin/basalt serve Mistral-5-Flash-422B-MXFP4.basalt \
  --gpu all --gpu-mode peer --max-context 131072 --max-running 1 --spec 4 --vision dynamic
```

**Measured on 5x RTX 3090 (`400W` GPU 0 / `350W` peers, 1 main + 4 peer) + 2x EPYC 7532 NPS4 (1 TiB DDR4):**
- **DeepSeek-V4.1-Flash-1214 (`1M`, `--kv fp16`, `--spec 6 --draft-experts 64`):**
  - Warm 5-workload mixed decode: **`71.8 tok/s`** (`dl 2.67`); coding/config **`79–131 tok/s`** (`98–101 tok/s` warm coding, **`81.5 tok/s`** at 166k depth); concurrent `bs=2` **`73.0 tok/s`**
  - Prefill (`1k` / `8k` / `16k` / `64k` / `166k` needles, all PASS): **`457` / `1,519` / `1,968` / `2,293` / `2,377 pp tok/s`** (peak 8k chunk **`2,814 pp/s`**, 131k chunk **`2,554 pp/s`**, `+65%` at 131k)
- **Mistral-5-Flash-422B (`131k`, FP8 KV, `--spec 4`, `--vision dynamic`):**
  - Prefill (`8k` / `16k` / `64k` needles, all PASS): **`1,370` / `1,418` / `1,375 pp tok/s`** (peak chunk `1,493 pp/s`, **7.31x** over baseline, `+9.7%` at 64k)
  - Warm mixed decode: **`42.0 tok/s`** (`49.0 tok/s` warm coding, **`43.0–49.2 tok/s`** at 64k depth)

---

## What Basalt-Ada Adds Over Upstream

- **Native `sm_89` CUDA kernels:** `hc_fused` `cp.async` fast paths, NVFP4/MXFP8/MMQ prefill, wide `Q8_0`/`Q6_K`/`Q5_K`/`Q4_K` decode, `Q6_K` AVX2 CPU offload, and `Q4_1`/`Q4_0` PLE table decode.
- **Hybrid `k8v4` paged KV streaming:** `--kv k8v4 --kv-resident` to fit long context on 8 GB to 16 GB cards.
- **MTP expert LRU cache:** RAM-backed MTP experts with a hot VRAM LRU cache on `<= 16 GiB` GPUs.
- **Memory trim (`POST /v1/trim` & `TRIM`):** Working-set and conversation trim command plus trim-before-stop grace window at RAM critical on Windows.
- **Legacy pack backfill (`--legacy-pack`) & converter guards:** `tools/convert/convert.py --legacy-pack`, `--compat-bf16` Q8_0 projections, `--ignore-meta`, and `dflash2/data` compatibility.

## Requirements

- Linux x86-64 with AVX2, or Windows 10 1903+ x64, with an NVIDIA Ada Lovelace GPU (`sm_89`, RTX 40-series) ([platforms](docs/platforms.md)).
- An NVIDIA driver of the R580 branch or newer, and the CUDA 13 toolkit (or its cuBLAS package): Basalt loads cuBLAS at run time.
- To build: CMake 3.30+ with Ninja and GCC 13+ on Linux, or Visual Studio 2022+ with its C++ workload on Windows.
- Enough system RAM for the experts that do not fit in VRAM.
- The prebuilt Linux archives need glibc 2.38 and a libstdc++ with `GLIBCXX_3.4.32` (GCC 13's), so they do not run on Ubuntu 22.04 (glibc 2.35). Build from source or use the container image there ([platforms](docs/platforms.md#release-archives)).

## Quick start

Either unpack a prebuilt archive (Linux and Windows x64) from a
[release](https://github.com/KurrynDev13/Basalt-Ada/releases) and make the server's Python environment in its folder with
[uv](https://docs.astral.sh/uv/getting-started/installation/):

```sh
cd basalt-ada-vX.Y.Z-linux-x64
uv sync                                 # .venv with the packages uv.lock pins, and a Python 3.12+ if the machine has none
```

Or build from source, which also makes `.venv` (and fetches uv when it is not installed):

```sh
git clone https://github.com/KurrynDev13/Basalt-Ada && cd Basalt-Ada
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=all
cmake --build build                     # bin/basalt, bin/basalt-bench, bin/basalt-vision
```

Optional, to build only some models (or add `-DPEER_AMPERE=ON` for `sm_86` peer expert tiers):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=qwen4exp
cmake --build build
```

Then check the machine. `basalt doctor` names each missing piece (driver, GPU, cuBLAS, Python packages) in one line with
its fix, and `basalt serve` runs the same checks before it starts. The Windows archive needs the CUDA 13 cuBLAS DLLs at
run time — `cublas64_13.dll` and `cublasLt64_13.dll` — beside `basalt.exe` or on `PATH`; `doctor` names the cuBLAS DLL
it could not load:

```sh
bin/basalt doctor
```

On Windows, run `.\bin\basalt.exe doctor` from PowerShell.

If you serve from a config file, run `bin/basalt doctor --config basalt_config.json` with the same file.
This checks the configured host, port and model paths. A bare `doctor` checks the default port 8080.

This example uses one Ada Lovelace card. From the Basalt-Ada folder, download the [Qwen4 NVFP4 pack](docs/models/qwen4-35b-a3b.md):

```sh
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

`uv tool run` runs the Hugging Face CLI in a separate Python environment. If CMake fetched `uv` during a source build,
replace `uv` in the command with the executable path printed after `made by` in the configure output. Quote the path if it
contains spaces. In PowerShell, use `& "<path-to-uv.exe>" tool run ...`.

Put the settings in `basalt_config.json`:

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen4-35B-A3B-NVFP4.basalt", "alias": "qwen4", "gpu": 0, "kv": "int8", "max-context": 8192 }],
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

On Windows, start it with `.\bin\basalt.exe serve --config basalt_config.json`. The console logs `loaded` when the weights are ready. A client can check the `loaded` field at `http://127.0.0.1:8080/health`.

Send the first message with the OpenAI-compatible API:

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
```

In PowerShell:

```powershell
$body = '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
(Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

See [configuration](docs/configuration/index.md) and [example configurations](docs/configuration/examples.md) for other context sizes and multi-GPU setups.
The server's own API reference is at `/openapi.json`, rendered as Swagger UI at `/docs` and ReDoc at `/redoc` ([api](docs/api.md)).

## Models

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
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) | [precision](docs/precision/mistral5.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |

Every model reads documents (PDF, text), and its drafter is on by default unless the table says otherwise.

STQ-Trellis (`v8`) packs use mixed-bitrate per-expert trellis quantization (1.50 to 4.00 bpw) for smaller VRAM/RAM footprints; supported for DeepSeek-V4.1-Flash (single GPU, two-GPU `--gpu-mode split`, and multi-GPU `--gpu-mode peer`, with lower KLD at matched size) and Qwen4-35B-A3B (single GPU), with further models to follow.

All models compared, with each one's context limit, flags and cards: [models](docs/models/index.md).

## Video

Qwen4-35B-A3B, Qwen3.8-Flash-Next and Qwen3.8-27B read video; DeepSeek, Hy4-flash, Inkling 2 Mini, ERNIE-5.5-Flash, Gemma 4, GLM-5.3-Flash and Mistral 5 Nano do not. A video is named like an image in a chat message, and needs
`--vision` and FFmpeg on the machine. Flash-Next decodes frames on the GPU with NVDEC; the 27B decodes them on the CPU.
How a request names a video, and the limits: [video](docs/running.md#video).

## Documentation

- **About:** [what Basalt is and who makes it](docs/about.md).
- **Run:** [running](docs/running.md), [metrics for sizing](docs/metrics.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md), [DeepSeek](docs/models/deepseek41.md),
  [Qwen3.8-27B](docs/models/qwen38-27b.md), [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md), [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md), [Hy4-flash](docs/models/hy4-flash.md), [Inkling 2 Mini](docs/models/inkling2.md),
  [ERNIE-5.5-Flash](docs/models/ernie55.md), [Gemma 4](docs/models/gemma4.md), [Mistral 5 Nano](docs/models/mistral5.md),
  [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality-suite.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).
- **Coding agents:** In a Basalt checkout, ask your agent to read [AGENTS.md](AGENTS.md) and follow [CONTRIBUTING.md](CONTRIBUTING.md) before changing or benchmarking Basalt.

## Credits

- **Upstream:** [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo (`jesdga95`) and [contributors](https://github.com/jesdga95/basalt/graphs/contributors).
- **Basalt-Ada contributors:** [KurrynDev13](https://github.com/KurrynDev13), [BenjaminBilbro](https://github.com/BenjaminBilbro), [briancappello](https://github.com/briancappello), [dunkman](https://github.com/dunkman), [akodoreign](https://github.com/akodoreign), [damien1141](https://github.com/damien1141), [chenwenqing550-source](https://github.com/chenwenqing550-source), [yusrmuttaqien](https://github.com/yusrmuttaqien), [raph559](https://github.com/raph559), and [BrilZliaN](https://github.com/BrilZliaN).
- **Code:** [Strata](https://github.com/Niko1221/Strata) (MIT), where Basalt started; [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash) [Google](https://huggingface.co/google) (Gemma 4) and [Mistral AI](https://huggingface.co/mistralai) (Mistral 5 Nano), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.

Thank you to everyone who has [contributed](https://github.com/jesdga95/basalt/graphs/contributors) or
[sponsored](https://github.com/sponsors/jesdga95) the project.

## License

MIT, see [LICENSE](LICENSE).
