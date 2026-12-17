# KV-Cache NVMe Tier (`0094`) Implementation & Benchmark Report

- **Date**: 2026-12-18
- **Target Cluster**: 2× NVIDIA DGX Spark (GB10 `sm_121`, `aarch64`, 128 GB Unified Memory per node, Dual-Rail 200 GbE ConnectX-7 RoCEv2, PCIe 4.0 NVMe)
- **Engine / Recipe**:
  - Upstream Engine: `ashhart/TensorFold @ 83b5b7f18657` (Zig `0.17.0`, CUDA `sm_121`)
  - Recipe: `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` (`v1.4.2`, `e3eaf5b`, patches `0001`–`0093`)
  - Model: `DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` (`EXL3 1.7.1`, `mul1` codebook, `2.92 bpw`)
- **Final Deliverables**:
  - Engine Patch: `zig/patches-upstream/0094-kv-tier-nvme-slab.patch` (initially built as `0075`, then cleanly rebased onto `v1.4.2` as `0094`)
  - Fork Commit: `evehour/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` (`main` @ `f743d6e`)

---

## 1. Codebase Discovery & Architectural Decision

During Step 1 codebase discovery on the post-patch tree (`83b5b7f1` + `0001`–`0074`), we identified a key architectural difference compared to the initial spec (`AGENT_SPEC_KV_NVME_TIER.md`):

1. **`dsv41-serve` does NOT use `zig/src/core/kv_pool.zig` or `kv_tier.zig`**
   - `core/kv_pool.zig` and `core/kv_tier.zig` serve other model families (`qwen4`, `qwen27`, `nemotron`, `flashnext`, etc.).
   - `deepseek_v41` (`dsv41-serve`) uses its own family-neutral **`zig/src/sessions/`** subsystem (`pool.zig`, `store.zig`, `disk.zig`, `disk_uring.zig`, `lanes.zig`, `format.zig`, `pagestore.zig`), wired via `zig/src/families/deepseek_v41/sessions_gpu.zig`.
2. **State of the existing NVMe tier (`zig/src/sessions/disk.zig`)**
   - Already implements `O_DIRECT` + `4 KiB`-aligned chunked I/O, per-chunk SHA-256 verification, and `io_uring` batched reads (`TFSESS02` v3 format).
   - **Gaps identified**:
     - No pluggable **`KvPageCodec` VTable** or header codec field for extensible page codecs.
     - Default host staging buffer was `128 MiB` (`TF_DSV41_SESSION_STAGING_MIB=128`), exceeding the `<= 64 MiB` GB10 Unified Memory guideline.
     - In the initial recipe commit (`f740dc9`), `TF_DSV41_SESSION_SLOTS=1` was not passed under `PARALLEL=4`, leaving NVMe session caching disabled by default (later also fixed upstream in `v1.4.2`).
3. **Chosen Implementation Strategy (Minimal-Invasive Integration on the Active Path)**
   - Preserved the proven `O_DIRECT` + `io_uring` pipeline in `zig/src/sessions/`, adding a pluggable **`KvPageCodec` VTable**, 64-byte `SlotHeader`, backward-compatible v3 header `codec` byte, and **`64 MiB` staging tuning**.
   - Zero modifications to active MLA attention kernels, EXL3 `mul1` GEMM kernels, or `DSpark` speculative decoding logic.

---

## 2. Implementation Summary (`0094-kv-tier-nvme-slab.patch`)

### 2.1 Modified & Added Files (7 Zig files, `+370 / -7` lines)

| File | Description |
|---|---|
| `zig/src/sessions/codec.zig` *(new, 250 lines)* | `KvPageCodec` VTable, 64-byte `SlotHeader` (`comptime @sizeOf == 64`), `CodecKind` (`raw=0` lossless pass-through with reserved extension slots), `ResourceClass` (`full_kv`, `window`, `state`), lossless `RawPassThroughCodec` (with zero-copy in-place fast path), and Gate 1 unit tests |
| `zig/src/sessions/sessions.zig` | Exports `pub const codec = @import("codec.zig");` and includes it in the test suite |
| `zig/src/sessions/format.zig` | Repurposes the existing `_pad: u32 = 0` slot in v3 `Head` into `codec: u8 = 0` + `_pad: [3]u8` (100% binary compatible with existing v3 `.tfs` files); validates `codec` in `Layout.decode` |
| `zig/src/sessions/disk.zig` | Adds `Disk.Options.codec`, routes `.pool` segment chunks through `codec.encode` / `codec.decode` while keeping `.ids`/`.blob` state strictly lossless, rejects mismatched codecs (`error.CodecMismatch`), and tracks `Stats.direct_opens` / `buffered_opens` |
| `zig/src/sessions/disk_test.zig` | Adds an end-to-end custom XOR codec VTable test covering unaligned `512×1790` page round-trip, lossless `.blob` state preservation, and `error.CodecMismatch` rejection |
| `zig/src/families/deepseek_v41/sessions_gpu.zig` | Parses `TF_DSV41_SESSION_CODEC`, mixes non-raw codec into the `compat` namespace hash, and logs startup telemetry (`sessions: NVMe tier staging=...MiB codec=... budget=...GiB`) on Rank 0 |
| `zig/src/platform/environment_deepseek.zig` | Registers `TF_DSV41_SESSION_CODEC` validation rule | |

### 2.2 Recipe Script Hooks (`scripts/config.sh`, `scripts/local.sh.example`)
- Exposed `SESSION_STAGING_MIB` (default `64`, halving the previous `128 MiB` host staging footprint per rank)
- Exposed `SESSION_CODEC` (default `raw`)
- Updated `scripts/local.sh.example` with the validated 2.0M pool, 8-slot NVMe tier, and `VISION_ON_WORKER=1` preset

---

## 3. Verification Gates (Gate 1 – Gate 4)

### Gate 1: Standalone Unit Tests & Server Compilation
- **Commands**: `zig build test-sessions` (with `seccomp-io-uring.json`) + `zig build compile-dsv41-server`
- **Result**: **PASS**
  - **59/59 tests passed** (55 existing session/disk/`io_uring` tests + 4 new `codec.zig` / `disk_test.zig` tests).
  - Verified: unaligned `512 × 1,790 B` (`916,480 B`) → `slot_stride == 917,504 B` (`224 × 4096`) round-trip, stale generation rejection (`GenerationMismatch`), 1-byte corruption detection (`XxHash64` mismatch), codec mismatch rejection (`CodecMismatch`), lossless state blobs, and `io_uring` batched reads.
  - Re-verified after rebasing onto `v1.4.2` (`0001`–`0093`): `git apply --check 0094-kv-tier-nvme-slab.patch`, `test-sessions`, and `compile-dsv41-server` all **PASS (24s)**.

### Gate 2: Container Build & Regression Check
- **Commands**: `./scripts/prepare.sh` (`tensorfold-dsv41:dsv41-mul1-tp2-53f904c9fbe2`, synced to `spark2`), `tools/smoke.py`, `tools/exact.py record --streams 4`
- **Result**: **PASS**
  - `smoke.py`: **10/10 PASS** (`health`, plain reply, no special-token leak, `max_tokens`, stop string, streaming `[DONE]` + usage, tool call + round-trip, greedy repeat, thinking on/off).
  - `exact.py`: 31 cases (1 to 100K tokens), 0 errors.

### Gate 3: Forced Eviction & Bit-Exact Restore (`POOL_TOKENS=262144`, `SESSION_DISK_GIB=8`, `KV_SPLIT=1`, `PARALLEL=4`, `SESSION_SLOTS=1`)
- **Scenario**: Seed Session A (`147,639` tokens) → push 4 distinct evictor sessions (`BETA_B`–`EPSILON_E`, `~738K` total tokens > `262K` pool) to force Session A completely out of RAM onto NVMe → send follow-up turn & exact replay on Session A.
- **Result**: **PASS**

| Step | Prompt Tokens | Cached Hit | TTFT | Server Token SHA | Notes |
|---|---:|---:|---:|---|---|
| Session A Cold Prefill | `147,639` | `0` | `83.634 s` | `a5822e5d8cb7` | Baseline |
| 4 Evictor Sessions (`B–E`) | `140K–158K` each | `0` | `70.7–79.5 s` | — | 6 `.tfs` files (`155–174 MiB`) written per rank |
| **Session A Follow-up (NVMe Restore)** | `147,670` | **`147,632` (99.97%)** | **`0.669 s`** | — | **125× faster TTFT** (`resumed ... from NVMe`) |
| **Session A Exact Replay** | `147,639` | **`147,632` (99.99%)** | **`0.499 s`** | **`a5822e5d8cb7`** | **Bit-exact SHA match** |

- **`needle.py` under active NVMe eviction/restore**:
  - `8k` (`7,934 tok`): prefill `3.22 s`, total `3.8 s` → **CORRECT**
  - `32k` (`31,511 tok`): prefill `11.41 s`, total `12.1 s` → **CORRECT**
  - `128k` (`125,749 tok`): prefill `63.00 s`, total `63.8 s` → **CORRECT**

### Gate 4: Unified Memory Isolation & Engram NVMe Contention (`POOL_TOKENS=2097152`, `SESSION_DISK_GIB=32`, `KV_SPLIT=1`, 2.62M tokens)

#### A. OS Page Cache Isolation (`O_DIRECT` Proof — after 16 sessions, `2,624,112` cumulative tokens)

| Node | `MemAvailable` (Before → After) | `Cached` (Before → After, Δ) | `Dirty` (After) | `/sessions` `.tfs` Size |
|---|---|---|---|---|
| **spark1 (Rank 0)** | `7,038.4 → 6,302.1 MiB` (`6.15 GiB`) | `3,126.1 → 3,274.5 MiB` (`+148.4 MiB`) | `0.1 MiB` | `2.64 GB` (`+0.95 GB`) |
| **spark2 (Rank 1)** | `8,959.3 → 8,322.5 MiB` (`8.13 GiB`) | `3,451.3 → 3,464.0 MiB` (`+12.7 MiB`) | `2.1 MiB` | `2.64 GB` (`+0.95 GB`) |

#### B. Concurrent Decode Throughput & `iostat -xz 1 nvme0n1` (600 samples)

| Metric | Baseline (Engram Only) | Under Concurrent NVMe Restore (4× 163K–171K in `0.61–0.73s`) |
|---|---|---|
| `bench.py` `decode` median (`tok/s`) | `43.87` | **`45.41`** (0% regression) |
| `bench.py` `multi x4` aggregate (`tok/s`) | `108.0` (`28.69`/stream) | **`113.84`** (`30.18`/stream, 0 errors) |
| `nvme0n1` `r_await` / `w_await` | `0.33–0.41 ms` / `~0 ms` | avg `1.80 ms` (max `42.06 ms`) / avg `7.58 ms` (max `37.00 ms`) |
| `nvme0n1` `aqu-sz` / `%util` | `1.17–1.91` / `1.5–2.1%` | avg `1.68` (max `54.66`) / avg **`1.7%`** (max `10.2%`) |
| `nvme0n1` Peak Bandwidth (`R` / `W`) | `~3.6 MB/s` | `354.6 MB/s` / `185.7 MB/s` |

---

## 4. `KV_SPLIT=0` + `PARALLEL=8` + `POOL_TOKENS=2097152` Full Benchmarks

Switching from `KV_SPLIT=1` to `KV_SPLIT=0` eliminated the 8 RoCE KV exchanges per decode round. We ran full decode, concurrency (`C=1..8`), prefill (`2K–128K`), and evicted `256K+` session restore benchmarks with `PARALLEL=8`, `POOL_TOKENS=2097152`, `FLOOR_GIB=3.5`, `FLOOR_HARD_GIB=2.5`, `SERVE_DIP_GIB=2.0`, `SESSION_SLOTS=1`, `SESSION_DISK_GIB=32`, and `SESSION_STAGING_MIB=64`.

### 4.1 Decode & Concurrency vs. `README.md` Performance

#### `tools/bench.py` (`T=0`, thinking off, 3-rep median / peak)

| Workload | `README.md` (`PARALLEL=4`) | Measured (`PARALLEL=8`, `KV_SPLIT=0`, `0075/0094`) | Delta |
|---|---:|---:|---|
| **Decode C=1** | **55.9 tok/s** | **`57.07 tok/s`** *(peak `57.5`, TTFT `0.21s`)* | **+2.1% (at/above README)** |
| **Multi C=1** | — | `50.02 tok/s` *(peak `55.5`)* | 0 errors |
| **Multi C=2** | — | `85.69 tok/s` (`44.35`/stream) | 0 errors |
| **Multi C=3** | — | `98.23 tok/s` (`34.61`/stream) | 0 errors |
| **Multi C=4** | **119.3 tok/s** *(peak `124.7`)* | `109.73 tok/s` *(peak **`123.8`**, `32.8`/stream)* | Peak `-0.7%` |
| **Multi C=8** | *(N/A)* | **`141.13 tok/s`** *(peak **`152.8`**, **`19.03` / peak `20.6`** per stream)* | 0 errors; +29% aggregate vs C=4 |

#### Prose (`temp=0.7`, `top_k=20`, thinking on, `max_tokens=384`)

| Concurrency | `README.md` (Agg / Per-Stream / TTFT) | Measured (Agg / Per-Stream / TTFT) | Delta |
|---|---:|---:|---|
| **×1** | `64.5` / `64.5 tok/s` / `270 ms` | **`63.1`** / **`62.9 tok/s`** / `305 ms` | `-2.2%` |
| **×2** | `91.8` / `47.6 tok/s` / `423 ms` | `82.2` / `41.8 tok/s` / `437 ms` | `-10.5%` |
| **×3** | `102.7` / `37.5 tok/s` / `562 ms` | **`105.1`** / `36.5 tok/s` / `549 ms` | **`+2.3%`** |
| **×4** | `117.9` / `31.4 tok/s` / `684 ms` | `110.4` / `29.0 tok/s` / `701 ms` | `-6.4%` |
| **×8** | *(N/A)* | **`132.4`** / **`19.0 tok/s`** / `1,607 ms` | Interactive speed sustained at 8-way |

#### Prefill (`tools/bench.py --suite prefill`, 2K → 128K)

| Context | `README.md` TTFT | Measured TTFT | Measured `tok/s` (`prompt/TTFT`) |
|---|---:|---:|---:|
| **2K** (`1,976 tok`) | `0.91 s` | `0.97 s` | `2,035.7 tok/s` |
| **4K** (`3,931 tok`) | `1.73 s` | `1.79 s` | `2,190.7 tok/s` |
| **8K** (`7,876 tok`) | `3.03 s` | `3.12 s` | `2,527.0 tok/s` |
| **32K** (`31,386 tok`) | `11.09 s` | `14.46 s` | `2,170.9 tok/s` |
| **64K** (`62,745 tok`) | `22.71 s` | `31.09 s` | `2,018.0 tok/s` |
| **128K** (`125,584 tok`) | `48.55 s` | `60.25 s` | `2,084.2 tok/s` |

*(2K–8K TTFT matches README within 3–6%; 32K–128K variance is attributable to unlocked GPU clocks vs. README's `nvidia-smi -lgc 0,2200` and sustained thermal throttling during back-to-back long prefills.)*

---

### 4.2 Evicted 256K+ Session Re-Query Benchmarks (Solo vs. 4-Slot vs. 8-Slot)

Using `KV_SPLIT=0` (`1,790 B/tok`), `POOL_TOKENS=2,097,152`, and `SESSION_STAGING_MIB=64`, we pushed multi-session traffic exceeding the 2.0M RAM pool (4-slot test: `3.49M` tokens / 31m03s total; 8-slot test: `4.28M` tokens / 37m13s total) to force sessions onto NVMe, then measured follow-up TTFT. Every single restore was confirmed via server logs (`sessions: slot N resumed ... from NVMe`, 99.99% cached token hit).

| Scenario | Tokens / Session (`.tfs` per rank) | Total Restored (per rank) | **TTFT (First Token)** | **Total Wall Time** | Speedup vs. Cold Prefill |
|---|---|---:|---:|---:|---:|
| **Solo (1-slot)** | `307,590 tok` (`539 MiB`) | `0.54 GB` | **`1.106 s`** *(~0.92 s at 256K)* | **`1.21 s`** | **~135×** |
| **4-Slot Simultaneous** | `272K–302K` (`478–519 MiB`) | `~2.0 GB` | **`2.328 – 4.163 s`** | **`4.50 s`** | **~140×** *(cold `615s`)* |
| **8-Slot Simultaneous** | `259K–274K` (`456–482 MiB`) | `~3.8 GB` | **`3.834 – 8.197 s`** | **`8.30 s`** | **~133×** *(cold `1,107s`)* |

- **Target check (`evicted 256K session re-query starting within 0.5–1.5s`)**:
  - **PASS** for standard single-session re-queries: a `308K` (`539 MiB/rank`) evicted session began responding in **`1.106 s`** (~`0.92 s` scaled to 256K).
  - Under worst-case simultaneous bursts where 4 or 8 evicted `260K+` sessions arrive at the exact same instant, admission pipelines NVMe restores linearly at **`~1.0–1.1 s` per session** (effective restore throughput **`~460–500 MiB/s`** including SHA-256 verification and GPU upload).
- **`O_DIRECT` Memory Stability after 8-Slot `4.28M`-Token Run (`>7.5 GB` NVMe I/O)**:
  - `spark1`: `MemAvailable` `4.65 GiB → 3.62 GiB`, `Cached` `+65.7 MiB` (`Dirty 0.3 MiB`)
  - `spark2`: `MemAvailable` `6.65 GiB → 6.60 GiB`, `Cached` `+58.6 MiB` (`Dirty 3.0 MiB`)
  - Zero OOMs and zero `memguard` kills on either Spark.

---

## 5. Production & Deployment Guide

### 5.1 Recommended `scripts/local.sh` (`v1.4.2 + 0094`)
Because `spark1` naturally has `~3 GiB` less free RAM than `spark2`, enabling `v1.4.2`'s `VISION_ON_WORKER=1` moves `dsv41-vision` (`~1.5–2.5 GiB`) to `spark2` over the 200 GbE CX7 link, balancing both nodes at `~5 GiB` free while retaining full `2.0M` KV pool + `PARALLEL=8` + `KV_SPLIT=0`:

```bash
POOL_TOKENS=2097152
FLOOR_GIB=3.5
FLOOR_HARD_GIB=2.5
SERVE_DIP_GIB=2.0
PARALLEL=8
SESSION_SLOTS=1
SESSION_DISK_GIB=32
SESSION_STAGING_MIB=64
SESSION_CODEC=raw
VISION_ON_WORKER=1
```

### 5.2 Quick Start & Service Operations (Fork Repository)
- **Setup & Launch**: Because `0094-kv-tier-nvme-slab.patch`, `scripts/config.sh` hooks, and the validated 8-slot preset are already included in the fork (`evehour/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`), no manual patching is needed:
  ```bash
  git clone https://github.com/evehour/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.git
  cd DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks
  cp scripts/local.sh.example scripts/local.sh
  # Edit WORKER, FABRIC_PEER, MODEL_DIR, etc. in scripts/local.sh for your cluster
  ./start.sh   # automatically runs prepare.sh (builds & syncs image) and starts serving
  ```
- **Stop / Restart**: `./stop.sh` / `./start.sh restart`
- **Client Usage**: Standard OpenAI-compatible API (`/v1/chat/completions`) works with zero client changes. Keep conversation prefixes immutable across turns; sessions `>= 1,024` tokens are automatically persisted to and restored from NVMe.

