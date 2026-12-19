# Task #18 단계 1 보고서: 학습 정의와 확인 도구

> **상태 (2026-12-15)**: 학습 정의와 확인 도구를 만들고 테스트했다. 계획 밖의 문제 하나(로컬 style 파일 줄바꿈)는 7절의 제안대로 고쳤다. **단계 1 완료 승인 (작업지시자, 2026-12-15)**

## 1. 결론

- R3~R7, R9, R10에 기준 문서 6.2절의 α를 넣었다 (a₁ = 2.53933, a₂ = 8.46444). 이제 서버에서 제출할 수 있다.
- 서버 확인용 `smoke_alpha`(탈, α = a₂, 50갱신)를 더했다. R4와 출력 폴더·갱신 수·평가 설정만 다르다.
- α = 0 학습(R1·R2·R8, seed 0 대조군, smoke)과 270M 정의의 명령은 바뀌지 않았다 (Task #14의 고정 명령 테스트로 확인).
- 새 도구 `gpu_train/check_run.py`는 받아 온 학습 폴더를 정의와 대조한다. 이미 받아 둔 α = 0 학습 6개(R1·R2·R8·R1s0·R2s0·R8s0)에 돌려 모두 통과했다.
- 테스트: `tests/test_gpu_train.py`, `tests/test_check_run.py` 71 passed. 전체는 6절.

## 2. 바꾼 것

| 파일 | 변경 |
|---|---|
| `gpu_train/runs.py` | 상수 `A1 = 2.53933`, `A2 = 8.46444`. R3·R5·R9는 `A1`, R4·R6·R10·R7은 `A2`. `smoke_alpha` 추가. smoke 계열의 공통 인자를 `SMOKE_EXTRA`로 묶었다 (값은 같다) |
| `gpu_train/check_run.py` | 새 파일. 아래 3절 |
| `tests/test_gpu_train.py` | "α 미정이라 거부" 테스트 7건을 지우고, 7개 학습의 설정(공통 설정 + α·λ) 확인 7건, α 값 확인 1건, `smoke_alpha` 확인 1건을 더했다. 고정 명령 테스트는 α = 0 학습만 보도록 조건을 좁혔다. `args R3`의 종료 코드 기대값을 1 → 0으로 바꿨다 |
| `tests/test_check_run.py` | 새 파일. 테스트 함수 21개 (매개변수 포함 37건) |

`src/`는 바꾸지 않았다.

## 3. `check_run`

```
python -m gpu_train.check_run R4            # runs/gpu/R4
python -m gpu_train.check_run R4 --dir 폴더
```

| 확인 | 내용 |
|---|---|
| 학습 설정 | `config.json`의 인자가 `runs.train_args`를 파싱한 값과 같다. `device`만 뺀다 |
| 스타일 입력 (α ≠ 0) | `style_sha256`의 features가 `inputs.sha256`의 특성 캐시 해시와, norm·w가 저장소 `style/norm.json`·`style/w_{기사}.json`의 해시와 같다. `w_p`가 지문 파일의 w와 같다 |
| 스타일 입력 (α = 0) | `style_sha256`, `w_p` 키가 없다 |
| 완료 | `DONE`이 있고, 마지막 train 기록의 갱신이 `total_steps`다 |
| 값 | train 기록의 loss, imitation, style, strength, grad_norm이 모두 있고 유한하다 |
| 스타일 항 | α ≠ 0이면 0이 아닌 기록이 있다. α = 0이면 모두 0이다 |

- 출력은 요약(갱신 수, 걸린 시간, 최대 메모리, 이어 간 횟수, 처음·마지막 손실 항, eval 기록 수)과 통과 여부다. 판정 지표는 내지 않는다.
- 종료 코드: 0 통과, 1 불일치, 2 폴더·파일 없음 또는 없는 학습 ID.

**기존 학습에 실행** (로컬 Docker):

| 학습 | 결과 | 갱신 | 걸린 시간 | 최대 메모리 |
|---|---|---|---|---|
| R1 | 통과 | 7,455 | 7.73시간 | 4.57 GiB |
| R2, R8, R1s0, R2s0, R8s0 | 모두 통과 | | | |

## 4. 테스트

`tests/test_check_run.py` (작은 가짜 학습 폴더와 가짜 style 폴더로):

- 통과: α > 0 학습, α = 0 학습, `device`만 다른 경우
- 설정 불일치 6가지 (alpha, lam, seed, lr, player, max_steps), 설정 키 없음
- 해시 불일치 3가지 (features, norm, w), `w_p` 불일치, α > 0인데 스타일 키 없음, α = 0인데 스타일 키 있음
- `DONE` 없음, 중간에 멈춤, train 기록 없음
- 값 5가지 × (NaN, 무한대), 값 없음
- α > 0인데 스타일 항이 모두 0, α = 0인데 스타일 항이 0이 아님
- 폴더 없음, 종료 코드, 입력 목록 읽기, 실제 `inputs.sha256`에 세 기사의 특성 캐시가 있는지

**변형 시험** (사본에서 19가지): 검사를 하나씩 끄거나 바꿔(설정 비교, 해시 비교, `w_p`, `DONE`, 마지막 갱신, 유한 판단, 스타일 항 켜짐·꺼짐, 입력 목록 주석, 특성 해시 경로, 종료 코드 등) 모두 테스트가 잡았다. 살아남은 변형은 없다.

**테스트를 작성하며 고친 것**:

1. 처음에는 α = 0 명령이 바뀌지 않았는지 보려고 변경 전 명령을 새로 저장했다. 같은 일을 하는 테스트(`GOLDEN_136M`, Task #14)가 이미 있어 새 것은 지웠다. 대신 기존 테스트의 대상 조건을 "α가 있는 136M 학습"에서 "α = 0인 136M 학습"으로 좁혔다. α > 0 학습은 새 설정 테스트가 맡는다.
2. 메시지의 조사("style_sha256가")를 "키가 있다"로 고쳤다.

## 5. 서버에서 할 일 (단계 2, push 뒤)

```bash
git pull                                  # 학습이 돌고 있지 않을 때
python -m gpu_train.runs list             # R3~R10, smoke_alpha가 "가능"
bash gpu_train/submit.sh smoke_alpha
```

## 6. 전체 테스트

- `pytest --ignore=tests/test_play_server.py`: **502 passed**, 경고 57 (7분 45초). #16 끝의 463에 `test_check_run.py` 37건과 `test_gpu_train.py` 순증 2건(7건 삭제, 9건 추가)이 더해졌다
- 실행 환경: 개발 이미지를 GPU 없이 일회용 컨테이너로 실행 (#16 단계 6과 같다)

## 7. 계획 밖에서 찾은 문제: 로컬 style 파일 줄바꿈 (승인, 반영)

- **현상**: 이 PC의 `style/*.json` 7개가 CRLF로 체크아웃되어 있다. git에는 LF로 저장되어 있다(`git ls-files --eol`: `i/lf w/crlf`). 저장소 설정이 `core.autocrlf = true`이고, `.gitattributes`에 `style/`이 없다.
- **영향**:
  - 로컬 `style/norm.json`의 SHA-256이 `5a79d3be…`로, 지문 파일에 적힌 값(`53932184…`, LF 기준)과 다르다.
  - 그래서 **로컬에서 α > 0 학습을 시작하면 `style_inputs`가 거부하고**, `check_run`도 회수한 학습의 norm·w 해시를 불일치로 낸다.
  - **서버는 영향이 없다.** 리눅스에서 받으면 LF라 해시가 맞는다 (a₁·a₂ 측정이 같은 검사를 통과했다).
- **제안**: `.gitattributes`에 `style/*.json text eol=lf`를 더하고, 로컬 `style/*.json`을 다시 체크아웃해 LF로 만든다. 파일 내용(git에 저장된 값)은 바뀌지 않는다. `*.sh`, `inputs.sha256` 등에 이미 쓰는 방식이다.
- 이 수정이 없으면 단계 2에서 `check_run smoke_alpha`를 로컬에서 돌릴 수 없다.
- **반영 (2026-12-15, 작업지시자 승인)**: `.gitattributes`에 `style/*.json text eol=lf`를 더하고 `style/*.json` 7개를 다시 체크아웃했다.
  - `git ls-files --eol style/`: 7개 모두 `i/lf w/lf attr/text eol=lf`
  - 로컬 `style/norm.json` SHA-256이 `53932184…`로 지문 파일 값과 같다. 세 기사(탈·카르포프·스미슬로프) 모두 지문의 norm 해시가 로컬 파일과, features 해시가 `inputs.sha256`의 특성 캐시 해시와 같다
  - pytest는 다시 돌리지 않았다 (로컬 Docker가 꺼져 있음). 테스트는 모두 임시 폴더의 style 파일을 쓰고 저장소 `style/`을 읽지 않으므로 이 수정의 영향을 받지 않는다

## 8. 다음 단계

단계 1 승인 → 커밋 → `devel` 병합과 push → 서버에서 `smoke_alpha` (단계 2).
