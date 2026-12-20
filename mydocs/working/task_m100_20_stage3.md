# Task #20 단계 3 완료 보고서: 구현

> **상태 (2026-12-20)**: 완료, 승인 (작업지시자, 2026-12-20)

## 결론

스타일 항 v2를 학습 코드에 연결했고, 파일럿 정의 P1~P6과 `smoke_target`을 만들었다. 기존 설정의 학습 결과는 바뀌지 않았다. 전체 pytest 637개가 통과했다(`tests/test_play_server.py` 제외). GPU에서는 아직 돌리지 않았다.

## 1. 바꾼 것

| 파일 | 내용 |
|---|---|
| `src/train/losses.py` | `target_style_loss`(손실과 이동량), `update_multiplier`(v 갱신). 기존 함수는 그대로다 |
| `src/data/dataset.py` | `Batch.ply`. v2를 쓸 때만 읽는다 |
| `src/train/train.py` | `--style-target`, `--kappa`, `--style-eta`, `--style-vmax`, v의 기록과 체크포인트 |
| `gpu_train/runs.py` | P1~P6, `smoke_target` |
| `gpu_train/check_run.py` | v2 설정, 목표, 국면 수, v 상한, 이동량 기록의 대조 |
| `tests/test_style_target.py` | 테스트 40개 |
| `tests/test_gpu_train.py` | 136M 명령 고정 검사의 대상에서 새 분할을 쓰는 정의를 뺐다. 기대하는 명령은 그대로다 |

- 네 인자는 함께 적어야 한다. 0이 아닌 `--alpha`와 같이 쓰면 시작 전에 오류로 멈춘다
- 시작할 때 train′, q 캐시, 특성 캐시, `norm.json`이 목표값을 잰 자료와 같은지 해시로 확인한다. P1과 P2는 v2를 쓰지 않아 이 확인이 없다. 대신 `check_run`이 국면 수를 `style/split20.json`과 대조한다
- 로그의 `style_shift`는 20갱신마다 **그 사이 모든 갱신**의 평균이다. 파일럿 규칙 ①(마지막 20%)을 이 값으로 계산한다. 기록 사이에서 끊겨도 이어진다
- 첫 갱신의 이동량은 `style_start`에 따로 남는다

## 2. 검증

| 항목 | 결과 |
|---|---|
| 옛 코드(`f932f07`)와 새 코드로 같은 학습 | α = 0, α = 0.5, γ = 1 모두 기록, LoRA, 설정이 비트 단위로 같다 (소형 모델, CPU, 16갱신) |
| 기존 폴더 14개의 `check_run`과 학습 명령 | 변경 전후의 출력이 글자까지 같다 (R1~R10, seed 0 세 개, `smoke_alpha`) |
| 손실과 기울기 | 손 계산과 같다. ply 20 미만과 합법수 1개 국면은 기여하지 않는다 |
| v 갱신식 | η를 고른 모의실험의 식과 같다 |
| 수렴 | 합성 자료에서 목표 아래와 위 어느 쪽에서 시작해도 목표에서 멈춘다 |
| 재개 | 끊었다 이은 학습이 끊지 않은 학습과 같다 (v 포함). 목표나 η가 바뀌면 거부한다 |
| 실제 136M과 탈 자료 | P5 설정이 CPU에서 2갱신 돌았다 (배치 4, 평가 4국면으로 줄임). 자료 해시 확인을 통과했다 |
| 전체 pytest | 637 passed (기존 563, 1·2단계 34, 이번 40) |

## 3. bfloat16 때문에 생기는 이동량

학습은 bfloat16으로 q를 계산하고 베이스는 float32 캐시를 쓴다. LoRA 효과가 0이어도 이동량이 생길 수 있어, 탈 dev 19국면으로 CPU에서 미리 쟀다.

| | complexity | material | king_attack | simplify | 길이 |
|---|---|---|---|---|---|
| bfloat16 | −0.0009 ± 0.0009 | +0.0004 ± 0.0005 | +0.0018 ± 0.0021 | −0.0001 ± 0.0019 | 0.002 |
| float32 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.000 |

(±는 표준오차)

- 치우침은 보이지 않지만 국면이 적어 확정할 수 없다. GPU의 bfloat16은 다를 수 있다
- **smoke의 멈춤 기준 0.005는 배치 하나(약 23국면)로 판단한다.** 위 표준오차로 보면 치우침이 없어도 길이가 0.003 안팎으로 나올 수 있어, 우연히 넘을 여지가 있다. 넘으면 계획대로 멈추고 보고하며, 더 많은 국면으로 다시 재서 원인을 가린다

## 4. 아직 없는 것

파일럿 규칙 ①~④를 계산하는 도구는 만들지 않았다. 구현 계획서의 단계 3 파일 목록에 없던 항목이다. 규칙은 이미 고정돼 있으므로, **파일럿 결과를 받기 전에** 만들어 커밋하는 것을 제안한다 (단계 4).

## 5. 단계 4에서 서버에서 실행할 것

```bash
python -m src.style.split                      # 분할 생성. "style/split20.json과 같다"가 나와야 한다
bash gpu_train/submit.sh smoke_target          # 먼저 50갱신. 결과를 보고 나머지를 낸다
bash gpu_train/submit.sh P1                    # P1~P6
DUMP_DATA_ROOT=data/split20 DUMP_OUT=runs/gpu/dump20 \
  bash gpu_train/submit_dump.sh runs/gpu/P1 runs/gpu/P2 runs/gpu/P3 runs/gpu/P4 runs/gpu/P5 runs/gpu/P6
```

덤프 폴더는 반드시 새로 쓴다. 기존 `runs/gpu/dump`는 다른 국면의 자료다.
