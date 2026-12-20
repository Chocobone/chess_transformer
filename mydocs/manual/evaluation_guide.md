# 평가 실행 가이드

기사별 어댑터를 기준 문서(`mydocs/tech/evaluation_criteria.md`)대로 판정하는 순서다. 서버 작업의 자세한 설명은 `gpu_train/README.md` 9절에 있다. 예시는 Task #19의 a₂ 어댑터(탈 R4, 카르포프 R10, 스미슬로프 R6)다.

**어댑터는 항상 탈, 카르포프, 스미슬로프 순서로 적는다.**

## 1. 자료 만들기

| 순서 | 작업 | 장소 | 명령 |
|---|---|---|---|
| 1 | 모델 출력 덤프 | 서버 moana-u1 | `bash gpu_train/submit_dump.sh runs/gpu/R4 runs/gpu/R10 runs/gpu/R6` |
| 2 | C2 대국 (대 Stockfish 300노드) | 서버 moana-u1 | `MATCH_CONCURRENT=24 bash gpu_train/submit_match.sh C2_R4:R4:sf:300:0-199 …` |
| 3 | C1 대국 (대 베이스) | 서버 moana-u8 | `MATCH_CONCURRENT=24 bash gpu_train/submit_match.sh C1_R4:R4:base:-:0-199 …` |
| 4 | C4 탐색 | 로컬 컨테이너, CPU | `QUALITY_WORKERS=14 bash gpu_train/quality.sbatch base R1 R8 R2 R4 R10 R6` |

- 노드는 설정 파일 사본의 `SBATCH_EXTRA=--nodelist=…`로 정하고 `SITE_ENV`로 고른다
- C4는 덤프를 읽으므로 1번이 끝난 뒤에 돌린다. 이미 탐색한 수는 캐시에서 쓴다. 실행 전에 `runs/gpu/quality/`를 복사해 둔다
- 덤프는 같은 노드에서, 대국은 torch 2.5.1과 Stockfish 19로 한다. α = 0 기준선과 조건을 맞추기 위해서다
- D 판정에는 α = 0(R1·R8·R2), seed 0(R1s0·R8s0·R2s0), a₁(R3·R9·R5), R7의 덤프와 C4, 그리고 seed 0을 뺀 모델의 C1이 모두 필요하다

## 2. 판정 계산

개발 컨테이너 `chess-transformer-dev`에서 CPU로 돌린다. 출력 폴더를 `O=runs/eval/task19/star`로 둔다.

```bash
O=runs/eval/task19/star; M="--match runs/gpu/match"; Q="--quality runs/gpu/quality"
python -m src.eval.judge runs/gpu/dump --main R4,R10,R6 --noise R1,R8,R2 --out $O/judge   # A1~A3, B1~B3, B10, B11, C3
python -m src.style.a56 --adapters R4,R10,R6 --out $O/a56.json                            # A5, A6
python -m src.style.b6 --judge R4,R10,R6 --out $O/b6.json                                 # B6
python -m src.eval.games judge $M $Q --dump runs/gpu/dump --models R4 R10 R6 --out $O/games   # C1, C2, C4
python -m src.eval.extra --adapters R4,R10,R6 $M --out $O/extra.json                      # 보조 A4, A7
python -m src.eval.causal $Q $M --out runs/eval/task19/causal.json                        # D
python -m src.eval.fingerprint --adapters R4,R10,R6 --b6 $O/b6.json --out $O/fingerprint.json --workers 12   # B4, B5, B8, B9
python -m src.eval.final $O --causal runs/eval/task19/causal.json                         # 종합 판정
```

- 마지막 두 줄만 순서를 지킨다 (`fingerprint`는 `b6.json`을, `final`은 앞의 결과를 모두 읽는다). 나머지는 동시에 돌려도 된다
- 로컬(Ryzen 7 7840U)에서 `fingerprint`는 프로세스 12개로 약 8분, 나머지를 동시에 돌리면 약 1분이 걸렸다
- 종합 판정은 `final.md`, `final.json`에 남는다. 입력이 없거나 어댑터가 서로 다르면 멈춘다

## 3. 지켜야 할 것

- 계산 방법이나 기준을 바꿔야 하면 **결과를 보기 전에** 기준 문서 2.7절의 절차로 정정한다
- 주 결과 어댑터는 a₂로 고정돼 있다. 다른 α의 결과는 탐색적으로만 보고한다
- 일부 결과만으로 중간 판정을 하지 않는다
