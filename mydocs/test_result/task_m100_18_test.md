# Task #18 테스트 결과: α > 0 학습

## 1. 서버 smoke (`smoke_alpha`, 단계 2)

작업지시자가 GPU 서버에서 `bash gpu_train/submit.sh smoke_alpha`를 실행했다 (2026-12-15). 아래는 작업 출력 `runs/gpu/logs/smoke_alpha*`의 전문이다. 작업지시자가 넘긴 원본은 `mydocs/test_result/smoke_test_result.md`.

설정: 탈, α = a₂ = 8.46444, λ = 1, 50갱신, 평가 25갱신마다 val 500국면 (`runs.py`의 `smoke_alpha`, R4와 출력 폴더·갱신 수·평가 설정만 다르다).

### 1.1 작업 출력

```
입력 확인 통과: 20개
sbatch: MOANA: Job submitted
제출: smoke_alpha 작업 228925 (사슬 2번, 로그 runs/gpu/logs/smoke_alpha_228925.out)
=== 2026-12-15 15:12:02 다음 작업 228925 예약 (사슬 2번, 이 작업이 끝난 뒤 시작)
=== 2026-12-15 15:12:02 smoke_alpha 시도 1 시작 (체크포인트 step 0)
{"type": "baseline", "imitation": 1.356114046804607, "top1": 0.656, "top3": 0.896, "regret": 0.011584872612496838, "regret_top1": 0.0, "band_violation": 0.2269073176048696, "strength": 0.005139145421679132}
{"type": "train", "step": 20, "epoch": 0, "lr": 7.795964517353735e-05, "grad_norm": 0.4492018520832062, "loss": -4.41107365489006, "imitation": 1.215879057883285, "strength": 0.0046423521016549785, "style": -0.6653239671140909, "positions_per_sec": 10.583801265272987, "elapsed": 60.46976852416992, "max_memory_gib": 4.571652412414551}
{"type": "eval", "step": 25, "imitation": 1.3546545401513577, "top1": 0.656, "top3": 0.896, "regret": 0.011557927961694076, "regret_top1": 1.2308955192565918e-06, "band_violation": 0.22650608362723143, "strength": 0.005120897011132911}
{"type": "train", "step": 40, "epoch": 0, "lr": 1.4033009983067452e-05, "grad_norm": 0.4707409739494324, "loss": -3.700454220175743, "imitation": 1.890031136572361, "strength": 0.005822384642669931, "style": -0.6611550804227591, "positions_per_sec": 14.072858820277922, "elapsed": 208.50419640541077, "max_memory_gib": 4.571652412414551}
{"type": "train", "step": 50, "epoch": 0, "lr": 1.2179748700879012e-07, "grad_norm": 0.39870724081993103, "loss": -5.275334723293781, "imitation": 1.3619632014306262, "strength": 0.004201798823487479, "style": -0.7846354208886623, "positions_per_sec": 10.882112201356893, "elapsed": 237.91025233268738, "max_memory_gib": 4.571652412414551}
{"type": "eval", "step": 50, "imitation": 1.3540066700074822, "top1": 0.656, "top3": 0.896, "regret": 0.011547767946496605, "regret_top1": 1.2308955192565918e-06, "band_violation": 0.22634775782283395, "strength": 0.005113978347857482}
=== 2026-12-15 15:17:46 smoke_alpha 완료 (시도 1회, step 50)
=== 2026-12-15 15:17:46 다음 작업 228925 취소
```

- 입력 확인이 20개로, α = 0 smoke(Task #10, 13개)보다 많다. #16에서 특성 캐시 등이 `inputs.sha256`에 더해졌기 때문이다.
- baseline 값은 α = 0 smoke와 소수 끝자리까지 같다 (같은 베이스, 같은 val 500국면).

### 1.2 α = 0 smoke(Task #10)와 비교

| 항목 | α = 0 smoke (2026-11-05) | `smoke_alpha` | 비율 |
|---|---|---|---|
| 50갱신 학습 시간 (`elapsed`, step 50) | 240.48 s | 237.91 s | 0.99 |
| `positions_per_sec` (step 20 / 40 / 50) | 10.36 / 14.00 / 10.83 | 10.58 / 14.07 / 10.88 | 약 1.0 |
| 작업 전체 (시도 시작 ~ 완료) | 5분 54초 | 5분 44초 | 0.97 |
| torch 최대 메모리 (`max_memory_gib`) | 4.571651 | 4.571652 | 같음 (약 2 KB 많음) |

### 1.3 손실 항 확인

- 모든 train 기록의 loss, imitation, strength, style, grad_norm이 유한하다. NaN·무한대 없음.
- style 항은 0이 아니다 (−0.665, −0.661, −0.785). 스타일 항이 켜졌다.
- loss = imitation + λ·strength + α·style가 기록과 맞는다 (손계산):
  - step 20: 1.215879 + 0.004642 + 8.46444 × (−0.665324) = −4.41107 (기록 −4.41107)
  - step 50: 1.361963 + 0.004202 + 8.46444 × (−0.784635) = −5.27533 (기록 −5.27533)
- eval 기록은 옮겨 적기만 하고 해석하지 않는다 (판정은 #19).

### 1.4 멈추는 조건 (구현 계획서 2단계)

| 조건 | 결과 |
|---|---|
| 메모리 부족 | 없음 (α = 0과 같은 4.57 GiB) |
| NaN | 없음 |
| 갱신당 시간이 α = 0의 1.5배 초과 | 아님 (0.99배) |

### 1.5 작업 기록과 GPU 사용량

- 작업 기록 `runs/gpu/meta/smoke_alpha_*.txt`: 작업 228924 (사슬 1/10), 노드 moana-u1, NVIDIA RTX A2000 6138 MiB, 드라이버 535.216.03, torch 2.5.1+cu121. 시작 15:11:58
- git HEAD `37934cc` (단계 1 커밋). 미커밋 변경: `gpu_train/site.env.example` 수정, `test_result/` (학습 정의와 무관)
- 명령의 `--alpha 8.46444 --lam 1.0`, 나머지는 α = 0 smoke와 같다
- `gpu_smoke_alpha.log` 마지막 5줄: GPU 전체 4,958 MiB (α = 0 smoke와 같다), 사용률 99~100 %, 온도 50~56

### 1.6 서버 `check_run` (2026-12-15)

서버 저장소에서 작업지시자가 실행했다. 처음에는 `(base)` 환경이라 `ModuleNotFoundError: numpy`로 실패했다. `check_run`은 학습 정의의 인자 파서를 쓰려고 `src.train.train`을 불러오므로 학습용 conda 환경이 필요하다. `training` 환경에서 다시 실행한 결과:

| 대상 | 결과 | 종료 코드 |
|---|---|---|
| `git log -1` | `37934cc` (HEAD = `origin/devel`) | |
| `git status --short gpu_train style src` | ` M gpu_train/site.env.example`만 | |
| `check_run R1` | 통과 (7,455갱신, 7.73시간, 4.57 GiB, eval 8) | 0 |
| `check_run smoke_alpha` | **불일치 1건**: `warmup_steps: config.json 5, 정의 200` | 1 |

`smoke_alpha`의 요약 출력(갱신 50/50, 0.07시간, 4.571652 GiB, 이어 간 횟수 0, 처음·마지막 손실 항, eval 2)은 1.1절의 기록과 같다. 설정의 나머지 키, 스타일 입력 해시 3개, `w_p`, `DONE`, 유한성, 스타일 항 켜짐은 모두 통과했다.

**불일치 원인: `check_run`의 오판 (학습은 정의대로 돌았다)**

- `src/train/train.py`는 워밍업을 `min(--warmup-steps, max(1, total_steps // 10))`으로 줄이고, 줄인 값을 `config.json`의 `warmup_steps`에 덮어쓴다. smoke는 50갱신이라 5가 된다.
- `check_run`은 이 키를 인자 기본값(200)과 그대로 비교했다. 그래서 짧은 학습에서는 늘 불일치가 난다.
- 학습률 기록이 워밍업 5와 맞는다: 갱신 20의 lr 7.795964517353735e-05, 갱신 50의 1.2179748700879012e-07은 워밍업 5·전체 50의 일정으로 계산한 값과 끝자리까지 같다 (워밍업 200이면 갱신 20에서 1e-05).
- 본 학습은 해당하지 않는다. 갱신이 수천 회라 10%가 200을 넘는다 (R1: 7,455갱신 → 745). 그래서 R1은 통과했다. 단위 테스트는 가짜 폴더에 정의값을 그대로 넣어 이 경우를 다루지 않았다.

### 1.7 `check_run` 수정 뒤 로컬 확인 (2026-12-15)

- 수정: `effective_warmup(정의값, total_steps)`로 기대 워밍업을 계산해 비교 (`train.py`와 같은 식). 가짜 학습 폴더도 줄어든 워밍업을 기록하게 바꾸고, 테스트 3개(6건)를 더했다
- `tests/test_check_run.py`, `tests/test_gpu_train.py`: 77 passed (71 + 6)
- 로컬 학습 6개(R1·R2·R8·R1s0·R2s0·R8s0) `check_run`: 모두 종료 코드 0
- 변형 시험: 사본에서 워밍업 보정을 지우면 7건이 실패한다 (새 테스트 3건: 짧은 학습 통과, 50갱신의 워밍업 6·200 검출. 나머지 4건은 줄어든 워밍업을 기록한 가짜 폴더로 통과를 기대하는 기존 테스트). 7,455갱신 경우는 보정과 무관해 그대로 통과한다
- 전체 `pytest --ignore=tests/test_play_server.py`: **508 passed**, 경고 57 (6분 13초). 단계 1의 502에 새 테스트 6건
- 서버 `check_run smoke_alpha` 재실행 (`d9d6c3e`, `training` 환경): **통과** (작업지시자 보고, 2026-12-15)
