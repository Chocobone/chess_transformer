# Task #14 단계4 완료 보고서: 캐시 회수·검증과 업로드 ②

## 수행 내용

서버에서 만든 270M 베이스 q 캐시 3개를 로컬에서 검증하고, 캐시를 더한 입력 17개를 Hugging Face에 올렸다(업로드 ②). 서버에서 17개가 모두 맞는 것을 확인했다. 업로드 중에 드러난 인코딩 문제를 고쳤다 (작업지시자 승인 11-30).

| 날짜 | 내용 |
|---|---|
| 11-26 | 캐시 검증 ①② (세 기사 통과), `make_manifest.sh` → 17개 |
| 11-30 | 136M 캐시와 값 비교, 업로드 ② (작업지시자), 원격 확인, 인코딩 수정 |
| 11-30 | 커밋 `51f1b4f`, `devel` push (작업지시자 승인), 서버 `fetch_inputs.sh` 17개 통과 (작업지시자) |

## 변경 파일

| 파일 | 변경 내용 | 커밋 |
|------|----------|------|
| `gpu_train/inputs.sha256` | 17개 (기존 14개 + 기사별 `base_q_270M.npz`) | `51f1b4f` |
| `gpu_train/inputs.hf` | 리비전 `89274bdcf4c590fd9efe687533411a9be75b4705`, 태그 `inputs-20261130` | `51f1b4f` |
| `gpu_train/upload_inputs.sh` | `read_text` 2곳, `write_text` 1곳에 `encoding="utf-8"` | `51f1b4f` |
| `gpu_train/fetch_inputs.sh` | `read_text` 1곳에 `encoding="utf-8"` | `51f1b4f` |

`src/`는 바꾸지 않았다.

## 캐시 검증 (해석 7)

11-26 19:17~20:21에 개발 컨테이너(CPU, torch 2.15.0)에서 돌렸다. 기록은 `runs/gpu/verify270/check_cache_20261126.txt`(git 제외)다. 세 기사 모두 종료 코드 0이다.

| 기사 | ① 구조 | ② train 최대 \|Δq\| | ② val 최대 \|Δq\| |
|---|---|---|---|
| tal | 통과 | 1.97e-6 | 2.03e-6 |
| karpov | 통과 | 9.5e-7 | 1.31e-6 |
| smyslov | 통과 | 8.3e-7 | 1.37e-6 |

②는 split마다 100국면이고 기준은 1e-3이다. `data/processed/{기사}/`의 캐시는 회수 묶음의 파일과 바이트까지 같다.

### 136M 캐시와 비교 (단계3 발견 사항 3)

전체 국면에서 `offsets`와 `actions`는 136M 캐시와 같고 q 값은 다르다. 크기가 같은 것은 배열 모양이 같아서라는 추정과 맞는다.

| 기사 | split | 국면 | 평균 \|Δq\| | 최대 \|Δq\| | 상관 | 최선 수가 같은 국면 | 값이 같은 q |
|---|---|---|---|---|---|---|---|
| tal | train | 79,493 | 0.0081 | 0.6140 | 0.9964 | 81.1% | 0.021% |
| tal | val | 3,880 | 0.0082 | 0.4234 | 0.9962 | 80.7% | 0.017% |
| karpov | train | 96,393 | 0.0080 | 0.6725 | 0.9966 | 79.2% | 0.014% |
| karpov | val | 5,213 | 0.0081 | 0.3516 | 0.9967 | 79.4% | 0.011% |
| smyslov | train | 93,178 | 0.0077 | 0.9133 | 0.9969 | 79.8% | 0.012% |
| smyslov | val | 4,753 | 0.0077 | 0.4097 | 0.9968 | 80.9% | 0.016% |

## 업로드 ②와 서버 확인

| 항목 | 값 |
|---|---|
| 저장소 | `chocobone/player_chessengine` (비공개) |
| 리비전 / 태그 | `89274bdcf4c590fd9efe687533411a9be75b4705` / `inputs-20261130` (태그가 이 리비전을 가리킴) |
| 원격 매니페스트 | 로컬 `inputs.sha256`과 바이트까지 같다 |
| 원격 입력 | 17개 해시 일치, 역슬래시 경로 없음 |

서버 출력 (작업지시자, moana-master, 11-30):

```
== chocobone/player_chessengine 리비전 89274bdcf4c590fd9efe687533411a9be75b4705 (inputs-20261130)에서 받기
Fetching 17 files: 100%|██████████| 17/17 [00:00<00:00, 60.59it/s]
받기 끝: 17개
입력 확인 통과: 17개
```

새 리비전이 표시되므로 서버의 `inputs.hf`는 새 버전이다. `fetch_inputs.sh`는 원격 매니페스트와 서버 git의 매니페스트를 바이트로 비교하므로 `inputs.sha256`도 새 버전이다. 서버의 `git rev-parse HEAD`는 받지 않았다.

## 발견 사항

1. **업로드 실행 중 로컬 환경 오류 3건.** 모두 `create_commit` 전에 멈춰, 원격에 잘못 올라간 파일은 없다.
   - Git Bash에 bash용 conda 설정이 없어 `conda activate`가 실패했다. `/c/ProgramData/miniconda3/etc/profile.d/conda.sh`를 `source`하면 된다.
   - `hf-tools`의 `etc/conda/activate.d/openssl_activate.sh`가 없는 `ssl/cacert.pem`을 `SSL_CERT_FILE`로 설정해 `FileNotFoundError`가 났다. 활성화 뒤 `SSL_CERT_FILE`을 `…/hf-tools/Library/ssl/cacert.pem`으로 `export`하면 된다.
   - 한국어 Windows 기본 인코딩(cp949)으로 매니페스트를 읽어 `UnicodeDecodeError`가 났다. 이번에는 `PYTHONUTF8=1`로 돌리도록 안내했고, 스크립트는 고쳤다.
2. **업로드 ①(11-18·19)이 같은 코드로 통과한 이유는 확인하지 못했다.** 당시 환경 변수 기록이 없다.
3. **인코딩 수정의 첫 시도에서 쓰기 1곳이 빠졌다.** 사본 시험에서 `inputs.hf`의 한글이 cp949로 쓰이는 것을 보고 커밋 전에 고쳤다. 원본 `inputs.hf`에는 영향이 없었다.

## 검증

| 항목 | 결과 |
|---|---|
| 해석 7 ①② | ✅ 세 기사 통과 |
| 서버 `check_inputs.sh` 17개 | ✅ (위 출력) |
| 기존 13개의 SHA-256이 그대로 | ✅ `270M.pt`까지 앞 14개의 해시 줄이 커밋본(`4830270`)과 같다. 서버 14개 확인이 빠져 있던 단계3의 ⚠️ 항목도 이것으로 확인됐다 |
| 로컬 `check_inputs.sh` 17개 | ✅ |
| 인코딩 수정 | ✅ `bash -n` 통과. Windows에서 `PYTHONUTF8` 없이 두 스크립트의 Python 부분을 HF 호출만 가짜로 바꿔 실행해 통과. `inputs.hf`는 UTF-8·LF 유지. 새 pytest는 추가하지 않았다 |
| pytest (개발 컨테이너, CPU, `test_play_server.py` 제외) | ✅ 310 passed, 8 skipped (`runs/{기사}_136M` 없음 3, Stockfish 없음 5). `upload_inputs.sh`의 `write_text` 수정 전에 돌렸다. 두 스크립트를 실행하는 테스트는 없다 |

## 다음 단계

5단계: 270M smoke와 실측. (작업지시자, 서버) A2000 노드에 고정해 `bash gpu_train/submit.sh smoke_270M`

## 커밋

`51f1b4f` Task #14 단계4: 업로드 ② (270M q 캐시 포함 입력 17개, HF 리비전 89274bdc), 입력 스크립트 인코딩 지정

`0f2807b` Task #14 단계4: 완료 보고서 (캐시 검증, 업로드 ②, 서버 17개 확인), 오늘 할일
