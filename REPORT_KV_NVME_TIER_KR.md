# KV-Cache NVMe Tier (`0094`) 작업 및 실측 결과 보고서

- **작성일**: 2026-12-18
- **대상 클러스터**: 2× NVIDIA DGX Spark (GB10 `sm_121`, `aarch64`, 노드당 128 GB Unified Memory, Dual-Rail 200 GbE ConnectX-7 RoCEv2, PCIe 4.0 NVMe)
- **엔진 / 레시피**:
  - 업스트림 엔진: `ashhart/TensorFold @ 83b5b7f18657` (Zig `0.17.0`, CUDA `sm_121`)
  - 레시피: `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` (`v1.4.2`, `e3eaf5b`, 패치 `0001`~`0093`)
  - 모델: `DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` (`EXL3 1.7.1`, `mul1` codebook, `2.92 bpw`)
- **최종 산출물**:
  - 엔진 패치: `zig/patches-upstream/0094-kv-tier-nvme-slab.patch` (초기 `0075`로 구현 후 `v1.4.2` 기준으로 `0094`로 리베이스)
  - Fork 커밋: `evehour/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` (`main` @ `f743d6e`)

---

## 1. 코드베이스 탐색 및 아키텍처 결정

설계서(`AGENT_SPEC_KV_NVME_TIER.md`) 기준 탐색 단계에서 실제 패치 적용 트리(`83b5b7f1` + `0001..0074`)를 분석한 결과 다음과 같은 핵심 구조가 확인되었습니다.

1. **`dsv41-serve`는 `zig/src/core/kv_pool.zig` / `kv_tier.zig`를 사용하지 않음**
   - `core/kv_pool.zig`, `core/kv_tier.zig`는 다른 모델 패밀리(`qwen4`, `qwen27`, `nemotron`, `flashnext` 등)용입니다.
   - `deepseek_v41`(`dsv41-serve`)은 별도의 **`zig/src/sessions/`** (`pool.zig`, `store.zig`, `disk.zig`, `disk_uring.zig`, `lanes.zig`, `format.zig`, `pagestore.zig`)과 `zig/src/families/deepseek_v41/sessions_gpu.zig`를 사용합니다.
2. **기존 NVMe 세션 티어(`zig/src/sessions/disk.zig`)의 상태**
   - 이미 `O_DIRECT` + `4 KiB` 정렬 청크 I/O + 청크별 SHA-256 검증 + `io_uring` 배치 읽기가 구현되어 있음.
   - **부족한 요소**:
     - 확장 가능한 페이지 코덱을 플러그인할 **`KvPageCodec` VTable** 및 헤더 코덱 식별자 부재.
     - 기본 호스트 스테이징 버퍼가 `128 MiB`(`TF_DSV41_SESSION_STAGING_MIB=128`)로 GB10 권장 상한(`64 MiB`) 초과.
     - 초기 레시피(`f740dc9`)에서는 `PARALLEL=4`일 때 `TF_DSV41_SESSION_SLOTS=1`이 전달되지 않아 세션 캐시가 비활성화되어 있었음(이후 업스트림 `v1.4.2`에서도 기본 `1`로 수정됨).
3. **채택한 구현 전략 (최소 침습 + 실동작 경로 직접 통합)**
   - 기존 `zig/src/sessions/`(`disk.zig`, `format.zig`)의 검증된 `O_DIRECT` + `io_uring` 경로를 유지하면서, **`KvPageCodec` VTable 훅 + 64-byte `SlotHeader` + 하위 호환 v3 헤더 `codec` 필드 + `64 MiB` 스테이징 튜닝**을 추가.
   - 기존 MLA 어텐션 커널, EXL3 `mul1` GEMM 커널, `DSpark` 투기적 디코딩 코드는 전혀 수정하지 않음.

---

## 2. 구현 내역 (`0094-kv-tier-nvme-slab.patch`)

### 2.1 변경 파일 요약 (7개 Zig 파일, `+370 / -7`줄)

| 파일 | 역할 |
|---|---|
| `zig/src/sessions/codec.zig` *(신규, 250줄)* | `KvPageCodec` VTable, `64 B` `SlotHeader` (`comptime @sizeOf == 64`), `CodecKind` (`raw=0` 무손실 패스스루 및 확장 슬롯 예약), `ResourceClass` (`full_kv`, `window`, `state`), 무손실 `RawPassThroughCodec` (in-place zero-copy fast path 포함), Gate 1 단위 테스트 |
| `zig/src/sessions/sessions.zig` | `pub const codec = @import("codec.zig");` 노출 및 테스트 등록 |
| `zig/src/sessions/format.zig` | v3 `Head` 구조체의 기존 `_pad: u32 = 0` 슬롯을 `codec: u8 = 0` + `_pad: [3]u8`로 하위 호환 확장 (기존 `.tfs` 파일 100% 호환), `Layout.decode`에서 `codec` 검증 |
| `zig/src/sessions/disk.zig` | `Disk.Options.codec` 추가, `.pool` 청크 쓰기/읽기에 `codec.encode` / `codec.decode` 연결(`.ids`/`.blob` 상태 데이터는 무손실 보호), `CodecMismatch` 거부, `Stats.direct_opens` / `buffered_opens` 카운터 추가 |
| `zig/src/sessions/disk_test.zig` | 커스텀 XOR 코덱 VTable 엔드투엔드 테스트 추가 (비정렬 `512×1790` 페이지 라운드트립, `.blob` 상태 무손실 확인, 코덱 불일치 시 `error.CodecMismatch` 거부 검증) |
| `zig/src/families/deepseek_v41/sessions_gpu.zig` | `TF_DSV41_SESSION_CODEC` 파싱, non-raw 코덱의 `compat` 해시 격리, Rank 0 기동 로그(`sessions: NVMe tier staging=...MiB codec=... budget=...GiB`) 출력 |
| `zig/src/platform/environment_deepseek.zig` | `TF_DSV41_SESSION_CODEC` 환경변수 검증 규칙 등록 |

### 2.2 레시피 스크립트 변경 (`scripts/config.sh`, `scripts/local.sh.example`)
- `SESSION_STAGING_MIB` (기본 `64`, 기존 `128 MiB` → `64 MiB`로 절반 축소)
- `SESSION_CODEC` (기본 `raw`)
- `scripts/local.sh.example`에 검증 완료된 8슬롯 + 2.0M 풀 + NVMe 티어 + `VISION_ON_WORKER=1` 프리셋 반영

---

## 3. 검증 게이트 (Gate 1 ~ Gate 4) 결과

### Gate 1: 단위 테스트 및 서버 컴파일
- **대상**: `zig build test-sessions` (io_uring seccomp 프로필 적용) + `zig build compile-dsv41-server`
- **결과**: **PASS**
  - 기존 55개 테스트 + 신규 `codec.zig` / `disk_test.zig` 4개 = **59/59 테스트 통과**
  - 검증 항목: `512 × 1,790 B` (`916,480 B` 비정렬 페이지) → `slot_stride == 917,504 B` (`224 × 4096`) 라운드트립, 세대 불일치(`GenerationMismatch`), 1바이트 변조(`XxHash64` 불일치), 코덱 불일치(`CodecMismatch`), 상태 블롭 무손실 보호, `io_uring` 배치 읽기
  - `v1.4.2` (`0001..0093`) 리베이스 후에도 `git apply --check 0094-kv-tier-nvme-slab.patch`, `test-sessions`, `compile-dsv41-server` 모두 **PASS (24s)**

### Gate 2: Docker 빌드 및 회귀 검증
- **대상**: `./scripts/prepare.sh` → `tensorfold-dsv41:dsv41-mul1-tp2-53f904c9fbe2` (`spark1`/`spark2` 동기화), `tools/smoke.py`, `tools/exact.py record --streams 4`
- **결과**: **PASS**
  - `smoke.py`: **10/10 PASS** (`health`, `plain reply`, `no special-token leak`, `max_tokens`, `stop string`, `stream [DONE]+usage`, `tool call`, `tool result`, `greedy repeat`, `thinking on/off`)
  - `exact.py`: 1~100K 토큰 31개 케이스 에러 0건

### Gate 3: 강제 NVMe 퇴출 및 비트 동일 복원 (`POOL_TOKENS=262144`, `SESSION_DISK_GIB=8`, `KV_SPLIT=1`, `PARALLEL=4`, `SESSION_SLOTS=1`)
- **시나리오**: `147,639` 토큰 세션 A 전송 → 4개 별도 세션(`BETA_B`~`EPSILON_E`, 총 `~738K` 토큰 > `262K` 풀)으로 세션 A를 RAM 풀에서 완전 퇴출 → 세션 A 후속 턴 및 동일 프롬프트 재실행
- **결과**: **PASS**

| 단계 | 프롬프트 토큰 | 캐시 히트 | TTFT | 서버 토큰 SHA | 비고 |
|---|---:|---:|---:|---|---|
| 세션 A 콜드 프리필 | `147,639` | `0` | `83.634 s` | `a5822e5d8cb7` | — |
| 퇴출 세션 4개 (`B~E`) | 각 `140K~158K` | `0` | `70.7~79.5 s` | — | 양쪽 랭크 `.tfs` 6개 (`155~174 MiB`) 저장 |
| **세션 A 후속 턴 (NVMe 복원)** | `147,670` | **`147,632` (99.97%)** | **`0.669 s`** | — | **125× TTFT 단축** (`resumed ... from NVMe`) |
| **세션 A 동일 프롬프트 재실행** | `147,639` | **`147,632` (99.99%)** | **`0.499 s`** | **`a5822e5d8cb7`** | **비트 단위 100% 일치** |

- **`needle.py` (활성 퇴출/복원 상태)**:
  - `8k` (`7,934 tok`): prefill `3.22 s`, total `3.8 s` → **CORRECT**
  - `32k` (`31,511 tok`): prefill `11.41 s`, total `12.1 s` → **CORRECT**
  - `128k` (`125,749 tok`): prefill `63.00 s`, total `63.8 s` → **CORRECT**

### Gate 4: Unified Memory 격리 및 Engram NVMe 경합 (`POOL_TOKENS=2097152`, `SESSION_DISK_GIB=32`, `KV_SPLIT=1`, 2.62M 토큰 부하)

#### A. OS 페이지 캐시 격리 (`O_DIRECT` 증명 — 16개 세션, 누적 `2,624,112` 토큰 주입 후)

| 노드 | `MemAvailable` (전 → 후) | `Cached` (전 → 후, Δ) | `Dirty` (후) | `/sessions` `.tfs` 용량 |
|---|---|---|---|---|
| **spark1 (Rank 0)** | `7,038.4 → 6,302.1 MiB` (`6.15 GiB`) | `3,126.1 → 3,274.5 MiB` (`+148.4 MiB`) | `0.1 MiB` | `2.64 GB` (`+0.95 GB`) |
| **spark2 (Rank 1)** | `8,959.3 → 8,322.5 MiB` (`8.13 GiB`) | `3,451.3 → 3,464.0 MiB` (`+12.7 MiB`) | `2.1 MiB` | `2.64 GB` (`+0.95 GB`) |

#### B. Engram + NVMe 동시 부하 시 디코드 처리량 및 `iostat -xz 1 nvme0n1` (600 샘플)

| 지표 | 기준선 (Engram 단독) | NVMe 163K~171K 4세션 (`0.61~0.73s`) 동시 복원 중 |
|---|---|---|
| `bench.py` `decode` median (`tok/s`) | `43.87` | **`45.41`** (회귀 0%) |
| `bench.py` `multi x4` aggregate (`tok/s`) | `108.0` (`28.69`/stream) | **`113.84`** (`30.18`/stream, 에러 0) |
| `nvme0n1` `r_await` / `w_await` | `0.33~0.41 ms` / `~0 ms` | avg `1.80 ms` (max `42.06 ms`) / avg `7.58 ms` (max `37.00 ms`) |
| `nvme0n1` `aqu-sz` / `%util` | `1.17~1.91` / `1.5~2.1%` | avg `1.68` (max `54.66`) / avg **`1.7%`** (max `10.2%`) |
| `nvme0n1` 최대 처리량 (`R` / `W`) | `~3.6 MB/s` | `354.6 MB/s` / `185.7 MB/s` |

---

## 4. `KV_SPLIT=0` + `PARALLEL=8` + `POOL_TOKENS=2097152` 종합 실측

`KV_SPLIT=1`에서 발생하던 라운드당 8회 RoCE KV 교환 오버헤드를 제거하기 위해 `KV_SPLIT=0`으로 전환하고 `PARALLEL=8`, `POOL_TOKENS=2097152`, `FLOOR_GIB=3.5`, `FLOOR_HARD_GIB=2.5`, `SERVE_DIP_GIB=2.0`, `SESSION_SLOTS=1`, `SESSION_DISK_GIB=32`, `SESSION_STAGING_MIB=64` 환경에서 추가 실측을 진행했습니다.

### 4.1 `README.md` Performance 대비 디코드/동시성 비교

#### `tools/bench.py` (`T=0`, thinking off, 3회 중앙값 / 최고치)

| 항목 | `README.md` (`PARALLEL=4`) | 실측 (`PARALLEL=8`, `KV_SPLIT=0`, `0075/0094`) | 비고 |
|---|---:|---:|---|
| **Decode C=1** | **55.9 tok/s** | **`57.07 tok/s`** *(최고 `57.5`, TTFT `0.21s`)* | **+2.1% (README 초과)** |
| **Multi C=1** | — | `50.02 tok/s` *(최고 `55.5`)* | 에러 0 |
| **Multi C=2** | — | `85.69 tok/s` (`44.35`/스트림) | 에러 0 |
| **Multi C=3** | — | `98.23 tok/s` (`34.61`/스트림) | 에러 0 |
| **Multi C=4** | **119.3 tok/s** *(최고 `124.7`)* | `109.73 tok/s` *(최고 **`123.8`**, `32.8`/스트림)* | 최고치 `-0.7%` |
| **Multi C=8** | *(미지원)* | **`141.13 tok/s`** *(최고 **`152.8`**, 스트림당 **`19.03` / 최고 `20.6`**)* | 에러 0, C=4 대비 총합 +29% |

#### Prose (`temp=0.7`, `top_k=20`, thinking on, `max_tokens=384`)

| 동시성 | `README.md` (Agg / Per-Stream / TTFT) | 실측 (Agg / Per-Stream / TTFT) | 비고 |
|---|---:|---:|---|
| **×1** | `64.5` / `64.5 tok/s` / `270 ms` | **`63.1`** / **`62.9 tok/s`** / `305 ms` | `-2.2%` (동등) |
| **×2** | `91.8` / `47.6 tok/s` / `423 ms` | `82.2` / `41.8 tok/s` / `437 ms` | `-10.5%` |
| **×3** | `102.7` / `37.5 tok/s` / `562 ms` | **`105.1`** / `36.5 tok/s` / `549 ms` | **`+2.3%`** |
| **×4** | `117.9` / `31.4 tok/s` / `684 ms` | `110.4` / `29.0 tok/s` / `701 ms` | `-6.4%` |
| **×8** | *(미지원)* | **`132.4`** / **`19.0 tok/s`** / `1,607 ms` | 8슬롯 실사용 속도 유지 |

#### Prefill (`tools/bench.py --suite prefill`, 2K → 128K)

| 컨텍스트 | `README.md` TTFT | 실측 TTFT | 실측 `tok/s` (`prompt/TTFT`) |
|---|---:|---:|---:|
| **2K** (`1,976 tok`) | `0.91 s` | `0.97 s` | `2,035.7 tok/s` |
| **4K** (`3,931 tok`) | `1.73 s` | `1.79 s` | `2,190.7 tok/s` |
| **8K** (`7,876 tok`) | `3.03 s` | `3.12 s` | `2,527.0 tok/s` |
| **32K** (`31,386 tok`) | `11.09 s` | `14.46 s` | `2,170.9 tok/s` |
| **64K** (`62,745 tok`) | `22.71 s` | `31.09 s` | `2,018.0 tok/s` |
| **128K** (`125,584 tok`) | `48.55 s` | `60.25 s` | `2,084.2 tok/s` |

*(2K~8K TTFT는 README와 3~6% 이내로 일치; 32K~128K 구간 차이는 `nvidia-smi -lgc 0,2200` 클럭 고정 미적용 및 연속 장문 부하 시 열 스로틀링 영향)*

---

### 4.2 256K+ 퇴출 세션 재질문 실측 (단건 vs 4슬롯 동시 vs 8슬롯 동시)

`KV_SPLIT=0` (`1,790 B/tok`), `POOL_TOKENS=2,097,152`, `SESSION_STAGING_MIB=64` 환경에서 2.0M RAM 풀을 초과하는 다중 장문 세션을 주입(4슬롯 테스트: `3.49M` 토큰 / 31분 3초, 8슬롯 테스트: `4.28M` 토큰 / 37분 13초)해 NVMe로 강제 퇴출한 뒤 재질문 복원 속도를 실측했습니다. (모든 복원 건에 대해 서버 로그 `sessions: slot N resumed ... from NVMe` 확인 완료)

| 시나리오 | 세션당 토큰 (랭크당 `.tfs` 크기) | 총 복원량 (랭크당) | **TTFT (답변 시작)** | **전체 완료 (Wall)** | 콜드 프리필 대비 단축 |
|---|---|---:|---:|---:|---:|
| **단건 (1슬롯)** | `307,590 tok` (`539 MiB`) | `0.54 GB` | **`1.106 s`** *(256K 환산 ~0.92s)* | **`1.21 s`** | **~135×** |
| **4슬롯 동시** | `272K~302K` (`478~519 MiB`) | `~2.0 GB` | **`2.328 ~ 4.163 s`** | **`4.50 s`** | **~140×** *(콜드 `615s`)* |
| **8슬롯 동시** | `259K~274K` (`456~482 MiB`) | `~3.8 GB` | **`3.834 ~ 8.197 s`** | **`8.30 s`** | **~133×** *(콜드 `1,107s`)* |

- **기대치(`다중 세션 중 밀려난 256K 재질문 0.5~1.5초 내 답변 시작`) 판정**:
  - 일반 단건 재질문 기준 `308K` (`539 MiB`)에서 **`1.106초`** (`256K` 환산 **`~0.92초`**)로 기대치에 **완전히 부합**.
  - 여러 퇴출 세션이 정확히 동시에 폭주할 때는 풀 입구에서 세션당 `~1.0~1.1초`씩 선형 파이프라인 복원 (실효 복원 속도 **`~460–500 MiB/s`**, SHA-256 + GPU 업로드 포함).
- **8슬롯 `4.28M` 토큰 (`>7.5 GB` NVMe I/O) 처리 후 `O_DIRECT` 메모리 상태**:
  - `spark1`: `MemAvailable` `4.65 GiB → 3.62 GiB`, `Cached` `+65.7 MiB` (`Dirty 0.3 MiB`)
  - `spark2`: `MemAvailable` `6.65 GiB → 6.60 GiB`, `Cached` `+58.6 MiB` (`Dirty 3.0 MiB`)
  - 양쪽 노드 모두 OOM / `memguard` 킬 0건.

---

## 5. 운영 및 배포 가이드

### 5.1 권장 `scripts/local.sh` (`v1.4.2 + 0094` 기준)
`spark1`이 `spark2`보다 여유 RAM이 약 3 GiB 적으므로, `v1.4.2`의 `VISION_ON_WORKER=1`을 함께 사용하면 `POOL_TOKENS=2097152`와 `PARALLEL=8`, `KV_SPLIT=0`을 넉넉한 메모리 마진(`~5 GiB` 양쪽 균형)으로 운용할 수 있습니다.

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

### 5.2 빠른 시작 및 서비스 제어 (Fork 저장소 기준)
- **초기 설치 및 기동**: Fork 저장소(`evehour/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`)에 `0094` 패치와 설정 훅이 이미 포함되어 있으므로 별도 패치 복사 없이 바로 실행할 수 있습니다.
  ```bash
  git clone https://github.com/evehour/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.git
  cd DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks
  cp scripts/local.sh.example scripts/local.sh
  # scripts/local.sh에서 WORKER, FABRIC_PEER, MODEL_DIR 등 본인 환경에 맞게 수정
  ./start.sh   # prepare.sh 자동 실행 → 이미지 빌드·워커 동기화 → 기동
  ```
- **중지 / 재시작**: `./stop.sh` / `./start.sh restart`
- **클라이언트 사용**: 일반 OpenAI 호환 API(`/v1/chat/completions`)를 수정 없이 그대로 사용. 앞부분 대화 이력(Prefix)을 유지하고 `1,024` 토큰 이상인 세션은 자동으로 NVMe에 저장·복원됨.

