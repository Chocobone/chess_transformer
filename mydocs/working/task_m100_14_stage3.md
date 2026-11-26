# Task #14 단계3 완료 보고서: 업로드 ①과 서버 캐시 생성

## 수행 내용

`270M.pt`가 든 입력 14개를 Hugging Face에 올리고(업로드 ①), 서버에서 기사별 270M 베이스 q 캐시 3개를 만들었다. 만든 캐시를 결과 저장소로 회수했다.

| 날짜 | 내용 |
|---|---|
| 11-18 | `hf-tools` 환경, 기존 입력 13개 받기, `make_manifest.sh --base-only` → 14개, 업로드 ① (리비전 `4ecda71`) |
| 11-19 | 매니페스트가 역슬래시 경로(`gpu_train\inputs.sha256`)로 올라간 문제를 고침 (`upload_inputs.sh`, `make_manifest.sh`). 업로드 ① 다시 하기 → 리비전 `ad3a65f3`, 태그 `inputs-20261119` |
| 11-19 | 서버 캐시 작업 1차 제출 (221634~221636). 세 작업 모두 입력 확인에서 종료 코드 2 |
| 11-23 | 결과 회수에 Hugging Face 경로 추가 (`gpu_train/README.md` 9절, 결과 저장소 `chocobone/player_chessengine-results`) |
| 11-24 | 1차 실패 원인 수정 (`cache.sbatch`, `b794c64`), `devel` push. 서버 2차 제출 (223597~223599) |
| 11-26 | 2차 작업 결과 회수 (`cache270_20261126_174040.tar.gz`) |

## 변경 파일

| 파일 | 변경 내용 | 커밋 |
|------|----------|------|
| `gpu_train/inputs.sha256` | 14개 (기존 13개 + `base_model/270M.pt`) | `75f3e95` |
| `gpu_train/inputs.hf` | 리비전 `ad3a65f375ee71ef65b997b85712ec7fee5ff29b` | `75f3e95` |
| `gpu_train/upload_inputs.sh` | 저장소 안 경로를 `as_posix()`로 만들고, 역슬래시 경로 파일을 지운다 | `75f3e95` |
| `gpu_train/make_manifest.sh` | `sha256sum --text` (Windows에서 `*` 표시가 붙지 않게) | `75f3e95` |
| `gpu_train/README.md` | 9절에 Hugging Face 결과 회수 경로 추가 | `65543cb` |
| `gpu_train/cache.sbatch` | 매니페스트에서 해시 줄만 대조, `CACHE_MANIFEST` 추가 | `b794c64` |
| `tests/test_gpu_cache.py` | 크기 주석 줄이 있는 매니페스트로 통과·불일치 테스트 추가, 기존 테스트 정정 | `b794c64` |

## 서버 캐시 작업 (2차)

모두 moana-u1(NVIDIA RTX A2000 6138 MiB, 드라이버 535.216.03), git HEAD `b794c64`, torch 2.5.1+cu121에서 돌았다. 명령은 `python -u scripts/cache_base_q.py --player {기사} --base base_model/270M.pt --data-dir data/processed/{기사}`다.

| 작업 | 기사 | 시작 | 끝 | 종료 코드 | train 국면 / 합법수 / 초 | val 국면 / 합법수 / 초 |
|---|---|---|---|---|---|---|
| 223597 | tal | 11-24 15:03:55 | 11-24 23:14:06 | 0 | 79,493 / 2,569,453 / 27,992.9 | 3,880 / 126,096 / 1,378.4 |
| 223598 | karpov | 11-24 23:14:06 | 11-25 08:32:55 | 0 | 96,393 / 3,046,386 / 31,739.1 | 5,213 / 169,029 / 1,758.3 |
| 223599 | smyslov | 11-25 08:32:56 | 11-25 17:39:42 | 0 | 93,178 / 2,936,495 / 31,149.1 | 4,753 / 152,701 / 1,622.2 |

세 작업 모두 `입력 확인 통과`, 검증 ① 구조 통과(`structure_ok: true`)로 끝났다. 처리 속도는 합법수 약 92~96개/초다. 세 기사를 차례로 돌려 모두 약 26.6시간 걸렸다.

| 캐시 | 크기 (bytes) | SHA-256 |
|---|---|---|
| `data/processed/tal/base_q_270M.npz` | 16,841,828 | `5598615cf2112b0f852a3fd19387f98c4e765ae7653583c429148aa7dc2f8756` |
| `data/processed/karpov/base_q_270M.npz` | 20,106,888 | `0523608655f672b837d4d94aa4bdb11d27b6728b840053fac330c7169a9e93fa` |
| `data/processed/smyslov/base_q_270M.npz` | 19,320,174 | `0191efb86553788ec16a0e8452a546ed2fcc5e7c7faf8f10846ee6f3875fd138` |

## 회수

| 항목 | 값 |
|---|---|
| 묶음 | `collect/cache270_20261126_174040.tar.gz` (결과 저장소 커밋 `4efb028a`) |
| 크기, SHA-256 | 34,423,527 bytes, `85ec9c974e37a84697d285279f42bc3a6f720b3898e603f5b0f4af4b15b0e00c` |
| 로컬 위치 | worktree `runs/gpu/collect/` (압축은 `runs/gpu/collect/cache270_20261126_174040/`에 풂) |
| 내용 | 캐시 3개, 작업 출력 6개 (1차 실패 3개 + 2차 3개), 작업 기록 3개 (2차) |

GPU 사용량 기록(`runs/gpu/logs/gpu_cache_*.log`)은 계획서 4단계의 묶음 명령에 들어 있지 않아 회수하지 않았다.

## 발견 사항

1. **1차 제출 실패 (11-19).** `cache.sbatch`가 매니페스트에서 `"  경로$"`로 끝나는 줄을 찾았는데, 머리의 크기 주석 줄(`# N bytes  경로`)도 걸려 4줄이 아니라 8줄이 나왔다. 매니페스트 자체는 정상이었다. 테스트는 입력 확인을 건너뛰거나(`CACHE_SKIP_INPUT_CHECK`) 매니페스트에 입력이 없는 경우만 봐서 놓쳤다. 해시 줄(`^[0-9a-f]{64}  `)만 대조하도록 고쳤고, 크기 주석 줄이 있는 매니페스트로 테스트를 더했다 (11-24 승인).
2. **업로드 ① 매니페스트 경로 (11-18).** Windows에서 올리면 저장소 안 경로가 역슬래시로 올라가, 정상 경로에는 예전 13개 매니페스트가 남았다. 서버 `fetch_inputs.sh`가 돌기 전에 찾아 고치고 다시 올렸다 (11-19 승인).
3. **270M 캐시 크기가 136M 캐시와 바이트까지 같다.** SHA-256은 모두 다르다. 국면 수·합법수 수가 같아 배열 모양이 같고, 압축하지 않은 npz라서 크기가 같은 것으로 본다. 값이 정말 다른지와 구조는 4단계 검증(해석 7 ①②)에서 확인한다.
4. **작업 기록의 입력 SHA-256 7개**(`270M.pt`, 기사별 `train.jsonl`·`val.jsonl`)가 모두 git의 `gpu_train/inputs.sha256`과 같다. 서버가 업로드 ①의 입력으로 캐시를 만들었다.
5. **서버 작업 사본의 미커밋 변경.** 작업 기록의 `git status`에 `M gpu_train/site.env.example`와 `?? test_result/`가 있다. `site.env.example` 되돌리기는 이미 이월 항목에 있다. 결과에는 영향이 없다 (캐시 작업은 `site.env`를 읽는다).
6. **서버의 `R1`·`R2`·`R8` 학습 폴더는 Task #11 원본 그대로다** (11-26 확인). `adapter.pt` SHA-256과 `DONE`이 Task #11 기록과 같고, 11-19 이후 학습 작업은 없다. `*_270M` 폴더도 없다.

## 검증

| 항목 | 결과 |
|---|---|
| 업로드한 리비전의 매니페스트가 git과 같다 | ✅ 리비전 `ad3a65f3`의 `gpu_train/inputs.sha256` blob이 git과 같다, 14개 해시 일치 (11-19) |
| 로컬 `check_inputs.sh` 14개 통과 | ✅ (11-19) |
| 서버 `check_inputs.sh` 14개 통과 | ⚠️ 서버 `fetch_inputs.sh` 출력은 아직 `test_result/`에 없다. 대신 세 캐시 작업이 모두 매니페스트 대조(작업마다 베이스 + 기사 입력 3개)를 통과해, 14개 중 10개가 서버에서 맞다. 나머지 4개(`136M.pt`, `base_q_136M.npz` 3개)는 이번 작업에 쓰이지 않는다 |
| 캐시 작업 | ✅ 3개 모두 종료 코드 0, 구조 검증 통과 |
| 회수 묶음 | ✅ 캐시 3개의 SHA-256이 서버 작업 기록과 같다 |

## 다음 단계

4단계: 캐시 회수·검증과 업로드 ②

1. 회수한 캐시를 worktree에서 검증한다 (해석 7 ① 구조, ② 다시 계산)
2. `data/processed/{기사}/`로 옮기고 `make_manifest.sh` → 17개
3. (작업지시자) 업로드 ② → `inputs.hf`
4. `devel` 반영과 push → (작업지시자, 서버) `git pull` → `fetch_inputs.sh` (17개 통과)

## 커밋

(승인 뒤 기록)
