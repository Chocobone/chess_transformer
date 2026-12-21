# GPU 서버 학습 (Slurm + Miniconda)

평가 기준 문서(`mydocs/tech/evaluation_criteria.md` 8.1절)의 학습 R1~R10을 Slurm GPU 서버에서 돌리는 절차다. 모든 명령은 **서버의 저장소 루트**에서 실행한다. 학습 코드(`src/train/train.py`)와 옵션의 뜻은 `mydocs/manual/training_guide.md`에 있다.

## 1. 개요

```
로컬                                서버 (로그인 노드)                   서버 (계산 노드, sbatch)
────                                ──────────────────                   ────────────────────────
upload_inputs.sh ─→ Hugging Face (비공개)
                         └──────→   site.env 채우기
                                    setup_env.sh (conda env, pytest)
                                    fetch_inputs.sh (받기, check_inputs.sh)
                                    submit.sh smoke  ─────────────→      train.sbatch smoke
                                    submit.sh R1 / R2 / R8  ──────→      train.sbatch R1 …
                                    submit_cache.sh tal … ────────→      cache.sbatch (270M q 캐시)
                                    collect.sh R1
                                    submit_eval.sh runs/gpu/R1 … ─→      eval.sbatch (재평가)
                                    submit_dump.sh runs/gpu/R1 … ─→      dump.sbatch (모델 출력 덤프)
                                    submit_match.sh 이름:… ───────→      match.sbatch (대국)
                                    submit_quality.sh base R1 … ──→      quality.sbatch (C4 탐색, CPU)
결과 묶음 HF·scp ←────────────
mydocs/test_result/에 정리
```

| 파일 | 하는 일 |
|---|---|
| `runs.py` | 학습 ID(R1~R10, seed 0 대조군 R1s0·R2s0·R8s0, smoke, α > 0 확인용 smoke_alpha, 270M용 R1_270M·R2_270M·R8_270M·smoke_270M)별 설정. `python -m gpu_train.runs list`로 목록을 본다 |
| `inputs.sha256`, `check_inputs.sh` | 입력 20개의 SHA-256과 확인 스크립트 (136M 13개 + 270M 4개 + 특성 캐시 3개) |
| `make_manifest.sh` | `inputs.sha256`을 다시 만든다 (입력을 바꿨을 때만, 로컬에서) |
| `inputs.hf` | 입력을 받을 Hugging Face 저장소 ID와 고정 커밋 해시 |
| `upload_inputs.sh` | 로컬에서 입력을 Hugging Face 비공개 저장소에 올리고 `inputs.hf`를 채운다 |
| `fetch_inputs.sh` | 서버에서 `inputs.hf`의 리비전을 받고 `check_inputs.sh`로 확인한다 |
| `environment.yml`, `setup_env.sh` | conda 환경 (Python 3.13). torch와 `requirements.txt`는 pip로 설치한다 |
| `site.env.example` | 서버마다 다른 값의 빈칸. `site.env`로 복사해 채운다 (git 제외) |
| `submit_cache.sh`, `cache.sbatch`, `check_cache.py` | 기사별 270M 베이스 q 캐시 생성과 검증 (7.1절) |
| `submit.sh` | 학습 하나를 sbatch로 제출한다 |
| `train.sbatch` | 작업 본문: 입력 확인, 기록, 학습, 재시도, 다음 작업 이어서 제출 |
| `collect.sh` | 결과를 tar.gz 하나로 묶는다 |
| `check_run.py` | 끝난 학습 폴더를 학습 정의와 대조한다 (9절 학습 폴더 대조) |
| `eval_adapter.py` | 학습 폴더 하나의 어댑터로 val 전체를 다시 재서 `log.jsonl`의 마지막 eval·baseline과 비교한다 (9절 재평가) |
| `submit_eval.sh`, `eval.sbatch` | 학습 폴더 여러 개의 재평가를 sbatch 작업 하나로 제출한다 |
| `submit_dump.sh`, `dump.sbatch` | 학습 폴더 여러 개의 모델 출력 덤프(`src/eval/dump.py`)를 sbatch 작업 하나로 제출한다 (9절 덤프) |
| `build_stockfish.sh` | (로컬) Stockfish 19 공식 릴리스 소스를 정적 링크로 빌드한다. 서버 glibc가 오래되어 공식 바이너리가 돌지 않기 때문이다 |
| `install_stockfish.sh` | 정적 빌드 파일을 SHA-256·CPU 지원·bench로 확인하고 `runs/tools/stockfish/`에 설치한다 (`setup_env.sh`가 부른다) |
| `submit_match.sh`, `match.sbatch` | 짝 대국 묶음 여러 개(`src/match/play.py`)를 sbatch 작업 하나로 제출한다 (9절 대국) |
| `submit_quality.sh`, `quality.sbatch` | C4 Stockfish 기준 수 품질 탐색(`src/match/quality.py`)을 CPU 작업으로 제출한다 (9절 C4) |
| `submit_alpha.sh`, `alpha.sbatch` | a₁·a₂ 기울기 측정(`scripts/measure_alpha.py`)을 GPU 작업으로 제출한다 (9절 a₁·a₂) |

결과는 모두 `runs/gpu/` 아래에 쌓인다 (git 제외).

| 경로 | 내용 |
|---|---|
| `runs/gpu/{ID}/` | `adapter.pt`, `checkpoint.pt`, `config.json`, `log.jsonl`, `DONE` |
| `runs/gpu/logs/{ID}_{작업ID}.out` | 작업의 표준 출력·오류 |
| `runs/gpu/logs/gpu_{ID}.log` | 60초마다 GPU 메모리(MiB)·사용률·온도 |
| `runs/gpu/meta/{ID}_{작업ID}.txt` | 작업 기록: 호스트, 커밋, GPU, torch, 명령, 시도별 결과 |
| `runs/gpu/meta/env_{시각}.txt` | `setup_env.sh`가 남긴 `pip freeze` |
| `runs/gpu/collect/` | `collect.sh`가 만든 묶음 |
| `runs/gpu/eval/` | 재평가 결과: `{폴더 이름}.json`·`.txt`, 기록 `meta_{작업ID}.txt`, GPU 로그 `gpu_{작업ID}.log` |
| `runs/gpu/dump/` | 모델 출력 덤프: `positions.npz`, `base.npz`, `{모델 ID}.npz`·`.json`·`.txt`, 기록 `meta_{작업ID}.txt`, GPU 로그 |
| `runs/gpu/match/{이름}/` | 대국: `games.pgn`, `index.jsonl`, `config.json`, `runs.jsonl`. 같은 폴더에 `{이름}.txt`(출력), `meta_{작업ID}.txt`, GPU 로그 |
| `runs/gpu/alpha/` | a₁·a₂: `alpha.json`(배치별 기울기 노름, 기사별 α, 중앙값), `alpha_{작업ID}.txt`(출력), `meta_{작업ID}.txt`, GPU 로그 |
| `runs/gpu/quality/` | C4: `best.jsonl`·`moves.jsonl`(탐색 캐시), `{모델 ID}.npz`, `quality.json`, `config.json`, `meta_{작업ID}.txt` |
| `runs/tools/` | Stockfish 정적 빌드 파일(`stockfish-dist/`)과 설치본(`stockfish/`), 오프닝 책 zip (로컬 선별용) |

## 2. 저장소 받기

```bash
git clone -b devel https://github.com/Chocobone/chess_transformer.git
cd chess_transformer
git log --oneline -1        # 학습할 커밋을 확인해 둔다. 작업 기록에도 남는다
```

- 계산 노드에서도 같은 경로로 보이는 곳(공유 파일 시스템)에 받는다. 이 경로를 `site.env`의 `REPO_DIR`에 적는다.
- 학습 도중에는 `git pull`을 하지 않는다. 이어서 제출된 작업이 바뀐 코드로 돌게 된다. 학습마다 작업 기록에 `git HEAD`와 미커밋 변경이 남는다.

## 3. 서버 설정 (`site.env`)

```bash
cp gpu_train/site.env.example gpu_train/site.env
```

빈칸을 채운다. 항목마다 확인하는 명령이 주석에 있다.

| 항목 | 내용 | 확인 |
|---|---|---|
| `REPO_DIR` | 저장소 절대 경로. `submit.sh`는 이 값이 실행한 저장소와 다르면 제출하지 않는다 | `pwd -P` |
| `CONDA_SH` | `<conda base>/etc/profile.d/conda.sh` | `conda info --base` |
| `CONDA_ENV` | 환경 이름 (기본 `chess-train`) | |
| `TORCH_INDEX_URL` | 비우면 PyPI 기본 torch 휠. 드라이버가 오래되어 기본 휠이 안 돌면 `https://download.pytorch.org/whl/cuXXX` | 계산 노드의 `nvidia-smi` 오른쪽 위 "CUDA Version" |
| `SBATCH_PARTITION`, `SBATCH_ACCOUNT`, `SBATCH_QOS` | 비우면 옵션을 붙이지 않는다 | `sinfo -s`, `sacctmgr -n show assoc user=$USER format=account,partition,qos` |
| `SBATCH_GRES` | GPU 요청 (기본 `gpu:1`) | `sinfo -o "%P %G"` |
| `SBATCH_TIME` | 작업 하나의 최대 시간. 파티션 한도 이하 | `sinfo -o "%P %l"` |
| `SBATCH_CPUS`, `SBATCH_MEM` | 기본 4개, 32G. 데이터 로더 worker가 2개다 | |
| `SBATCH_EXTRA` | 그 밖의 sbatch 옵션, 공백으로 구분 (예: `--constraint=a100`) | |
| `CHAIN_MAX` | 학습 하나에서 이어서 제출하는 작업 수 상한 (첫 작업 포함, 기본 10) | |

- `site.env`는 bash가 `source`하는 파일이다. `=` 앞뒤에 공백을 넣지 않는다.
- 값 앞에 `export`를 붙이지 않는다. `SBATCH_PARTITION` 같은 이름은 sbatch가 직접 읽는 환경변수 이름과 같다. export하지 않으면 `submit.sh`가 옵션으로 바꿔 붙인 값만 쓰인다.
- 설정이 맞는지는 제출하지 않고 명령만 출력해 본다:

  ```bash
  SBATCH_DRY_RUN=1 bash gpu_train/submit.sh smoke
  ```

## 4. 환경 구성

로그인 노드에서 실행한다. pytest는 입력 파일 없이도 돈다.

```bash
bash gpu_train/setup_env.sh
```

1. 환경 `CONDA_ENV`가 없으면 `environment.yml`로 만든다 (conda-forge, Python 3.13). 있으면 만들지 않는다
2. pip로 torch를 설치하고(`TORCH_INDEX_URL`이 있으면 그 주소에서), 이어서 `requirements.txt`를 설치한다. 입력 받기에 쓰는 `huggingface_hub`도 여기서 설치된다
3. 버전을 출력하고 `pytest -q` 전체를 돌린다
4. `pip freeze`를 `runs/gpu/meta/env_{시각}.txt`에 남긴다

- 끝에 `N passed`, 종료 코드 0이면 된다.
- 로그인 노드에 GPU가 없으면 "GPU 안 보임 (로그인 노드면 정상)"이 나온다. GPU 인식은 smoke 작업이 확인한다.
- 다시 실행해도 된다. 환경은 그대로 두고 설치와 확인만 다시 한다.

## 5. 입력 받기

베이스 가중치와 전처리 데이터·q 캐시·특성 캐시는 git에 없다. 20개 파일, 1,963,936,319 bytes(약 1.8 GiB)다 (136M용 13개 660,418,156 bytes + `270M.pt`와 270M q 캐시 3개 + 스타일 특성 캐시 `features.npz` 3개 164,276,634 bytes, Task #16). 목록과 SHA-256은 `gpu_train/inputs.sha256`에 있다.

### Hugging Face에서 받기 (기본)

입력은 Hugging Face Hub의 **비공개** 저장소에 있다. `gpu_train/inputs.hf`에 저장소 ID(`HF_REPO`)와 받을 커밋 해시(`HF_REVISION`)가 고정돼 있다.

**토큰** (처음 한 번):

1. huggingface.co → Settings → Access Tokens → **Fine-grained** 토큰을 만든다
2. 권한은 그 저장소(`HF_REPO`)의 **Read access to contents** 하나만 준다. 쓰기 권한은 주지 않는다
3. 서버에서 로그인한다. 토큰은 `~/.cache/huggingface/token`에 저장되고, 저장소에는 남지 않는다

```bash
conda activate chess-train      # 4절의 환경. hf 명령이 여기 들어 있다
hf auth login                   # 토큰을 붙여 넣는다. git 자격 증명 저장은 묻지 않으면 건너뛴다
hf auth whoami                  # 계정 이름이 나오면 된다
```

`hf auth login` 대신 `HF_TOKEN` 환경변수를 써도 된다. 이때도 토큰을 `site.env`나 저장소 안 파일에 적지 않는다.

**받기**:

```bash
bash gpu_train/fetch_inputs.sh
```

1. `inputs.hf`의 리비전에서 `inputs.sha256`을 먼저 받아 git의 `inputs.sha256`과 비교한다. 다르면 멈춘다
2. 매니페스트에 적힌 파일만 저장소 루트의 같은 경로로 받는다. 이미 받은 같은 파일은 다시 받지 않는다
3. `check_inputs.sh`를 돌린다. 끝에 `입력 확인 통과: 20개`가 나와야 한다

- 받는 중 생기는 `.cache/huggingface/`(저장소 루트)는 git 제외다. 다음 받기에서 같은 파일인지 판단하는 데 쓰이므로 지우지 않는다.
- **입력이 갱신되면**: 로컬에서 새로 올리고 `inputs.hf`를 커밋한다 (11절, 처음 올리기도 같다). 서버에서는 학습이 돌고 있지 않을 때 `git pull` 후 `fetch_inputs.sh`를 다시 실행한다.

### 직접 전송 (대안)

로컬에서 서버로 ssh가 되면 Hugging Face 없이 옮길 수 있다. ssh가 되는 머신의 저장소 루트에서 실행한다 (로컬 개발 컨테이너에는 `rsync`·`scp`·`ssh`가 없다).

```bash
# -R은 상대 경로를 그대로 유지한다
rsync -avR --progress \
  base_model/{136M,270M}.pt \
  data/processed/{tal,karpov,smyslov}/{train.jsonl,val.jsonl,stats.json,base_q_136M.npz,base_q_270M.npz,features.npz} \
  사용자@서버:/서버의/저장소/경로/
```

rsync가 없으면 같은 상대 경로로 `scp`한다. 옮긴 뒤 서버에서 `bash gpu_train/check_inputs.sh`로 확인한다.

### 확인

```bash
bash gpu_train/check_inputs.sh      # "입력 확인 통과: 20개"가 나와야 한다
```

하나라도 다르거나 없으면 그 파일 이름이 나오고 종료 코드 1로 끝난다. `fetch_inputs.sh`를 다시 실행하거나 그 파일을 다시 옮긴다. `train.sbatch`도 학습 전에 이 확인을 하고, 실패하면 종료 코드 2로 끝난다.

## 6. smoke (본 학습 전에 반드시)

탈 데이터로 50 갱신, 평가는 val 앞쪽 500국면만 한다. 로컬 RTX 4070 Ti에서 2분 걸렸다.

```bash
bash gpu_train/submit.sh smoke
squeue -u $USER                       # 대기·실행 중인지 본다
cat runs/gpu/logs/smoke_*.out         # 끝나면
```

확인할 것:

| 항목 | 어디서 | 기대 |
|---|---|---|
| 입력 확인 | 작업 출력 첫 줄 | `입력 확인 통과: 20개` |
| GPU | `runs/gpu/meta/smoke_*.txt`의 `GPU:`, `torch:` 줄 | GPU 이름이 나오고 `GPU 보임 True` |
| 완료 | 작업 출력 끝, `runs/gpu/smoke/DONE` | `smoke 완료 (시도 1회, step 50)` |
| 다음 작업 | 작업 출력, `sacct --name=smoke` | `다음 작업 … 예약` 뒤 `다음 작업 … 취소`. sacct에 두 번째 작업이 `CANCELLED`로 남는다 |
| baseline | `runs/gpu/smoke/log.jsonl` 첫 줄 | 아래 기준값과 같아야 한다 |
| 메모리 | `log.jsonl`의 `max_memory_gib`, `gpu_smoke.log` | 로컬은 4.57 GiB, GPU 전체 최대 6,270 MiB |

**baseline 기준값** (로컬 RTX 4070 Ti, torch 2.14.1+cu130). 베이스 모델로 val 앞쪽 500국면을 평가한 값이라 학습 설정·seed와 관계없다:

| 항목 | 값 |
|---|---|
| imitation | 1.3561140506193041 |
| top1 | 0.656 |
| top3 | 0.896 |
| regret | 0.011584872650681064 |
| band_violation | 0.2269073169492185 |
| strength | 0.005139145441353321 |

- top1·top3는 정확히 같아야 한다. 나머지는 GPU·torch 버전에 따라 끝자리가 다를 수 있다. 소수 넷째 자리까지 같으면 정상이다.
- 다르면 입력 파일(5절)이나 코드 커밋(2절)이 다르다. 본 학습을 시작하지 않는다.
- 로컬 smoke 어댑터의 SHA-256은 `806fc7ff6923b7a5fa590252100898af16c731d133e3be2b8df2a0a7b1fe633f`다. 다른 GPU에서는 달라도 된다. 참고로만 적는다.

smoke를 다시 돌리려면 `runs/gpu/smoke/`를 지운다. `DONE`이 있으면 작업이 바로 끝난다.

### smoke_alpha (스타일 항이 켜진 학습 확인, Task #18)

R4와 같은 설정(탈, α = a₂ = 8.46444)으로 50 갱신을 돈다. α > 0 학습을 새 환경에서 처음 돌리기 전에 실행한다.

```bash
bash gpu_train/submit.sh smoke_alpha
python -m gpu_train.check_run smoke_alpha      # 끝나면 (학습용 conda 환경)
```

- baseline은 위 기준값과 같아야 한다 (베이스 평가라 α와 관계없다). train 기록의 `style`은 0이 아니어야 한다.
- 서버 실측 (RTX A2000): 50 갱신 237.91초(α = 0의 0.99배), `max_memory_gib` 4.57, GPU 전체 최대 4,958 MiB.

## 7. 본 학습

R1~R10과 seed 0 대조군 R1s0·R2s0·R8s0을 모두 실행할 수 있다.

| α | 탈 | 스미슬로프 | 카르포프 |
|---|---|---|---|
| 0 | R1 (seed 0: R1s0) | R2 (seed 0: R2s0) | R8 (seed 0: R8s0) |
| a₁ = 2.53933 | R3 | R5 | R9 |
| a₂ = 8.46444 (주 결과) | R4 | R6 | R10 |
| a₂, λ = 0 (기력 항 ablation) | R7 | | |

- α > 0 학습은 특성 캐시(`features.npz`, 5절 입력)와 `style/`의 지문 파일도 읽는다 (학습 가이드 "스타일 항")

- R1s0·R2s0·R8s0은 대응하는 R1·R2·R8과 seed(0)만 다르다. 잡음 바닥(기준 문서 4.3절 B3) 쌍으로 쓴다 (Task #11). 기존 seed 0 어댑터 `runs/{player}_136M/`은 Task #5 수정 전 코드로 로컬에서 학습한 것이라 쓰지 않는다

```bash
python -m gpu_train.runs list        # ID, 기사, α, λ, seed, 실행 가능 여부
bash gpu_train/submit.sh R1
bash gpu_train/submit.sh R2
bash gpu_train/submit.sh R8
bash gpu_train/submit.sh R1s0         # seed 0 대조군. R2s0, R8s0도 같은 방식
```

- 학습마다 출력 폴더가 서로 달라 동시에 제출해도 된다. 각각 GPU 1개를 쓴다. GPU 할당이 빠듯하면 하나씩 제출한다.
- 학습 1회는 로컬 RTX 4070 Ti 기준 약 3.1~3.6시간이다 (7,455~9,039 갱신, 평가 1회 약 3분 × 8~10회). 서버 GPU에 따라 다르다. smoke의 `positions_per_sec`로 짐작한다 (로컬은 약 25).
  - 서버 실측 (RTX A2000 6 GB, Task #11): 탈 7시간 56분, 스미슬로프 9시간 19분, 카르포프 10시간 4분. 처리량 약 10.5~10.8국면/초, 평가 1회 12~16분, GPU 전체 최대 5,020 MiB. 결과는 `mydocs/test_result/task_m100_11_test.md`
  - α > 0 (RTX A2000, Task #18의 7회): 탈 7시간 51~52분, 스미슬로프 9시간 22~29분, 카르포프 10시간 6~9분. 메모리와 처리량도 α = 0과 같은 수준이다 (학습 가이드 6절). 결과는 `mydocs/test_result/task_m100_18_test.md`
- **`SBATCH_TIME`이 학습 시간보다 짧아도 된다.** 작업은 시작할 때 같은 학습의 다음 작업을 `--dependency=afterany`로 예약해 둔다. 시간 제한으로 끊기면 다음 작업이 체크포인트에서 이어 간다.
  - 체크포인트는 200 갱신(로컬 약 4~5분)마다 저장된다. 끊길 때마다 최대 그만큼과 시작 시간을 잃는다.
  - 학습이 끝나면 예약해 둔 다음 작업을 취소한다.
  - 다음 작업은 시작할 때 체크포인트가 앞 작업 동안 전진했는지 본다. 전진하지 않았으면 더 예약하지 않고 멈춘다.
  - 이어서 제출은 `CHAIN_MAX`개에서 멈춘다.
- 학습 도중 오류(예: 원인 불명 CUDA 오류)가 나면 같은 작업 안에서 20초 뒤 체크포인트에서 다시 시작한다. 최대 10회까지 시도하고, 체크포인트가 전진하지 않은 채 연속 3회 실패하면 멈춘다. 멈출 때는 예약한 다음 작업도 취소한다.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`는 `train.sbatch`가 붙인다 (학습 결과는 바꾸지 않는다, 학습 가이드 6절).
- 같은 이름의 작업이 이미 대기 중이거나 실행 중이면 `submit.sh`가 제출하지 않는다.

## 7.1 270M 베이스 (Task #14, #15)

270M 어댑터 학습의 준비는 #14, 본 학습은 #15에서 한다. 설정은 136M의 R1·R2·R8과 `--base base_model/270M.pt`, `--max-moves-per-forward 48`만 다르다.

```bash
bash gpu_train/submit.sh smoke_270M   # 50 갱신. 먼저 돌린다
bash gpu_train/submit.sh R8_270M      # 본 학습 (#15). 카르포프부터 돌려 메모리를 확인한다
```

- **노드를 고정한다.** `site.env`의 `SBATCH_EXTRA=--nodelist=moana-u1`(RTX A2000). `submit.sh`는 이 값을 `site.env`에서 읽는다.
- **메모리** (smoke 실측, A2000 6,138 MiB): `max_memory_gib` 5.22, GPU 전체 5,722 MiB. 본 학습은 이보다 크다.
  - 한 국면의 합법수는 쪼개지 않으므로, 한도보다 합법수가 많은 국면은 혼자 한 묶음이 된다. **한도를 48보다 낮춰도 최대 메모리는 줄지 않는다.** 세 학습의 최대 묶음은 한도 48과 32에서 모두 66·66·68개(R1·R2·R8)다.
  - R8_270M은 1,110번째 갱신에서 68개 묶음이 나온다. GPU 전체는 약 5.8~6.0 GiB로 외삽했고, A2000은 5.99 GiB라 **들어간다고 보장할 수 없다**. R8_270M의 실측이 확인한다.
  - 메모리 부족이 나면 같은 갱신에서 되풀이될 수 있다 (10절). 폴더를 지우지 말고 로그를 남긴다.
- **시간 추정** (A2000, smoke 처리량과 136M 평가 횟수 기준): R1 약 17시간, R2 약 20시간, R8 약 22시간. 136M 실측(7.9·9.3·10.1시간)의 약 2.1~2.2배다.
- **q 캐시**: `bash gpu_train/submit_cache.sh tal karpov smyslov`. 기사마다 작업 하나, A2000에서 8.2~9.3시간이다. 검증을 통과한 캐시가 이미 있으면 건너뛴다. 지금 리비전에는 캐시 3개가 들어 있어 다시 만들 필요가 없다.

## 8. 상태 확인과 취소

```bash
squeue -u $USER                                      # 실행 중(R)과 이어서 대기 중(PD, Dependency)
tail -f runs/gpu/logs/R1_<작업ID>.out                # 진행 (train 줄은 20 갱신마다)
grep '"eval"' runs/gpu/R1/log.jsonl | tail -1        # 마지막 평가
grep '^===' runs/gpu/meta/R1_*.txt                   # 작업별 시도·예약·완료 기록
sacct --name=R1 --format=JobID,State,Elapsed,ExitCode,NodeList
```

- **학습 하나를 멈출 때는 이름으로 취소한다: `scancel -n R1 -u $USER`.** 실행 중인 작업 번호만 취소하면 `afterany`로 예약된 다음 작업이 시작되어 학습을 이어 간다.
- 멈춘 학습을 다시 시작할 때는 같은 명령(`submit.sh R1`)으로 제출한다. 항상 `--resume`이 붙어 있어 체크포인트에서 이어 간다.
- 처음부터 다시 하려면 `runs/gpu/R1/`을 지우고 제출한다.

## 9. 결과 회수

### 학습 폴더 대조 (`check_run`, Task #18)

학습이 끝나면 먼저 서버에서, 폴더를 가져온 뒤 로컬에서 한 번 더 실행한다.

```bash
git log -1 --oneline
git status --short gpu_train style src         # 학습 정의를 바꾼 미커밋 변경이 없는지
python -m gpu_train.check_run R4; echo "종료 코드 $?"
```

- torch와 numpy가 필요하다. 서버에서는 학습용 conda 환경에서, 로컬에서는 개발 컨테이너(`chess-transformer-dev`)에서 실행한다. GPU는 필요 없다.
- 확인하는 것: `config.json`의 설정, 스타일 입력의 SHA-256과 w_p, `DONE`, 마지막 갱신 번호, train 기록의 값이 모두 유한한지. 판정 지표는 내지 않는다.
- 종료 코드: 0 통과, 1 불일치, 2 폴더나 파일이 없음. 다른 폴더는 `--dir`로 준다.
- 학습이 끝나기 전에는 `DONE`이 없다는 불일치가 나온다.

### 묶기

서버에서:

```bash
bash gpu_train/collect.sh R1          # → runs/gpu/collect/R1_{시각}.tar.gz
```

- 넣는 것: `adapter.pt`, `config.json`, `log.jsonl`, `DONE`, 작업 출력(`R1_*.out`), GPU 로그, 작업 기록(`R1_*.txt`), 최신 `pip freeze`, `SUMMARY.txt`
- `checkpoint.pt`(재개용)는 넣지 않는다.
- `DONE`이 없으면 경고하고 묶는다. 중간 확인용이다.
- `SUMMARY.txt`에 들어가는 것:
  - 완료 표시, `adapter.pt` 크기와 SHA-256
  - baseline 줄, 마지막 eval·train 줄
  - 재개 횟수와 step
  - 작업별 시도 기록

로컬로 가져온다. 저장소 루트에 바로 풀지 않는다. 아래는 R1 묶음 예이고, 캐시·대국 등 `runs/gpu/collect/`의 다른 묶음도 같은 방법으로 옮긴다.

### Hugging Face로 옮기기 (기본)

결과 묶음은 입력 저장소와 다른 비공개 저장소 `chocobone/player_chessengine-results`의 `collect/` 아래에 올린다. 입력 저장소에 섞지 않고, 서버 토큰의 쓰기 범위를 결과 저장소 하나로 줄이기 위해서다.

- 서버 토큰: **결과 저장소에만 쓰기 권한을 준 fine-grained 토큰**을 쓴다. 입력을 받는 데 필요한 읽기 권한(`chocobone/player_chessengine`)도 같은 토큰에 넣거나, 입력을 받을 때만 따로 로그인한다.
- 로컬 토큰: 결과 저장소를 읽을 수 있어야 한다.

서버에서 (저장소 루트, 묶음을 만든 뒤):

```bash
source gpu_train/site.env
source "$CONDA_SH" && conda activate "$CONDA_ENV"
hf auth login                      # 처음 한 번
python - runs/gpu/collect/R1_*.tar.gz <<'EOF'
import sys
from pathlib import Path
from huggingface_hub import HfApi
repo = "chocobone/player_chessengine-results"
api = HfApi()
api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
assert api.repo_info(repo, repo_type="model").private, f"{repo}가 공개 저장소다"
for f in sys.argv[1:]:
    c = api.upload_file(path_or_fileobj=f, path_in_repo=f"collect/{Path(f).name}",
                        repo_id=repo, repo_type="model", commit_message=f"결과 {Path(f).name}")
    print(Path(f).name, c.oid)
EOF
sha256sum runs/gpu/collect/R1_*.tar.gz
```

같은 이름의 파일을 다시 올리면 덮어쓴다(이전 것은 저장소 이력에 남는다). 출력된 파일 이름, 커밋 해시, SHA-256을 기록해 둔다.

로컬에서 (저장소 루트, `huggingface_hub`가 있는 환경. 예: `conda activate hf-tools`):

```bash
python - <<'EOF'
from huggingface_hub import hf_hub_download
name = "R1_20261109_135827.tar.gz"    # 서버 출력의 파일 이름
print(hf_hub_download("chocobone/player_chessengine-results", f"collect/{name}",
                      repo_type="model", local_dir="runs/gpu"))   # → runs/gpu/collect/{name}
EOF
sha256sum runs/gpu/collect/R1_*.tar.gz     # 서버 값과 같아야 한다
mkdir -p runs/gpu/collect/R1 && tar -xzf runs/gpu/collect/R1_*.tar.gz -C runs/gpu/collect/R1
```

`local_dir="runs/gpu"`로 받으면 저장소 안 경로 `collect/…`가 이어져 `runs/gpu/collect/`에 들어간다. `runs/gpu/.cache/huggingface/`에 내려받기 기록이 생기는데, `runs/`는 git 제외 폴더다.

### 직접 전송 (대안)

로컬에서 서버로 ssh가 되면:

```bash
scp '사용자@서버:/서버의/저장소/경로/runs/gpu/collect/R1_*.tar.gz' runs/gpu/collect/
sha256sum runs/gpu/collect/R1_*.tar.gz
mkdir -p runs/gpu/collect/R1 && tar -xzf runs/gpu/collect/R1_*.tar.gz -C runs/gpu/collect/R1
```

원격 경로를 작은따옴표로 감싸야 로컬 셸이 `*`를 먼저 풀지 않는다.

### 정리

`mydocs/test_result/task_m100_{N}_test.md`에 정리한다. `{N}`은 그 학습을 맡은 이슈 번호다. 정리할 항목은 학습 가이드 7절과 같다.

- 실행 명령 전체와 환경변수, GPU 종류, 코드 커밋 → 작업 기록 파일
- 시도별 시작·종료 시각, 종료 코드, 재개 step → 작업 기록의 `===` 줄. 중단 지점은 작업 출력에서 실패한 시도의 마지막 `train` 줄로 적는다
- `config.json`
- baseline 줄, 모든 eval 줄, 마지막 train 줄 몇 개
- 처리량, `max_memory_gib`, GPU 전체 사용량 최대(MiB와 ÷1024 GiB), 평가 1회 시간
- `adapter.pt` 크기와 SHA-256
- 이어서 제출한 작업 목록 (`sacct --name=R1` 출력)
- 오류가 났다면 오류 메시지 전문

### 재평가 (`submit_eval.sh`)

받은 어댑터가 학습 끝의 가중치 그대로인지 확인한다. 학습 폴더마다 val 전체를 다시 재서, 그 폴더 `log.jsonl`의 마지막 eval 줄과 baseline 줄과 비교한다. 평가 조건(데이터, 손실 설정, 묶음 크기, float32)은 폴더의 `config.json`에서 읽어 학습 때와 같게 맞춘다.

```bash
SBATCH_DRY_RUN=1 bash gpu_train/submit_eval.sh runs/gpu/R1 runs/gpu/R2 runs/gpu/R8   # 명령만 확인
bash gpu_train/submit_eval.sh runs/gpu/R1 runs/gpu/R2 runs/gpu/R8
squeue -u $USER                                   # 작업 이름 eval
tail -f runs/gpu/logs/eval_<작업ID>.out
```

- 폴더를 차례로 평가한다. 서버(RTX A2000)에서 폴더 하나에 12~16분, 셋에 약 45분이다. `SBATCH_TIME`이 이보다 짧으면 끊긴다. 재평가는 이어서 제출하지 않는다.
- 학습과 GPU를 따로 받으므로 학습 중에 제출해도 된다.
- 판정은 서버 smoke(6절)와 같다. **top1·top3는 정확히 같고, 나머지 지표는 차이가 5 × 10⁻⁵ 미만**이어야 통과다.
- 하나가 실패해도 나머지는 평가한다. 작업 종료 코드는 모두 통과면 0, 하나라도 실패나 오류면 1, 입력 확인 실패면 2다.
- 결과는 `runs/gpu/eval/`에 쌓인다.

| 파일 | 내용 |
|---|---|
| `{폴더 이름}.json` | 지표별 다시 잰 값, 기록값, 차이, 판정. `adapter.pt` SHA-256, 장치, torch 버전, 걸린 시간 |
| `{폴더 이름}.txt` | 사람이 읽는 출력. 마지막 줄이 `판정: 통과` 또는 `판정: 실패` |
| `meta_{작업ID}.txt` | 대상, 호스트, git HEAD와 미커밋 변경, GPU, torch, 폴더별 시작·끝, 마지막의 판정 표 |
| `gpu_{작업ID}.log` | 60초마다 GPU 메모리·사용률·온도 |

- 판정 표에서 `실패`는 값이 다르다는 뜻이다. `오류(종료 코드 N)`는 평가가 끝나지 않았다는 뜻이다(파일 없음, 입력 불일치 등). 해당 `.txt`에 원인이 있다.
- 같은 폴더 이름(`runs/gpu/R1`과 `runs/R1` 등)은 결과 파일이 겹치므로 함께 제출할 수 없다.
- 다시 돌리면 같은 이름의 결과 파일을 덮어쓴다. 기록 파일은 작업마다 따로 남는다.
- 서버 밖(로컬)에서 직접 돌릴 수도 있다: `python -m gpu_train.eval_adapter runs/gpu/R1 --baseline --json 결과.json`. 입력(`data/processed/`)과 베이스가 있어야 한다.

로컬로 가져올 때는 묶어서 옮긴다:

```bash
tar -czf runs/gpu/collect/eval_$(date +%Y%m%d_%H%M%S).tar.gz runs/gpu/eval runs/gpu/logs/eval_*.out
```

### 모델 출력 덤프 (`submit_dump.sh`)

평가 기준 문서의 특성 없는 지표(A1~A3, B2·B3·B10, C3)를 계산하기 위한 모델 출력을 남긴다 (Task #12). 학습 폴더마다 세 기사 val 전체(S_val, 13,846국면)에서 합법수별 log π를 저장한다. 지표와 판정은 덤프를 로컬로 가져와 `python -m src.eval.judge`로 계산한다(GPU 불필요).

**모든 모델을 같은 계산 노드에서 덤프한다.** 정책 거리(B2·B3)는 모델 사이의 작은 차이를 재므로, GPU 기종 차이가 섞이지 않게 한다. `site.env`의 `SBATCH_EXTRA`에 노드를 적는다:

```bash
# gpu_train/site.env
SBATCH_EXTRA=--nodelist=moana-u1      # RTX A2000 (R1·R2·R8 학습과 같은 기종)
```

```bash
SBATCH_DRY_RUN=1 bash gpu_train/submit_dump.sh runs/gpu/R1 runs/gpu/R2 runs/gpu/R8 runs/gpu/R1s0 runs/gpu/R2s0 runs/gpu/R8s0
bash gpu_train/submit_dump.sh runs/gpu/R1 runs/gpu/R2 runs/gpu/R8 runs/gpu/R1s0 runs/gpu/R2s0 runs/gpu/R8s0
squeue -u $USER                                   # 작업 이름 dump
tail -f runs/gpu/logs/dump_<작업ID>.out
```

- 첫 폴더를 덤프할 때 `positions.npz`(국면 정보)와 `base.npz`(캐시의 베이스 q로 만든 정책, CPU)를 만든다
- RTX A2000에서 모델 하나에 약 42분, 6개에 약 4.2시간이다. `SBATCH_TIME`은 5시간 이상으로 둔다. 끊기면 같은 명령으로 다시 낸다. 이미 덤프했고 대조를 통과한 모델은 건너뛴다
- 모델마다 자기 기사 val의 7개 지표를 덤프 파일로 다시 계산해 `log.jsonl`의 마지막 eval·baseline과 대조한다. 규칙은 재평가와 같다
- 판정 표: `통과`, `실패`(대조 값이 다름), `오류(종료 코드 N)`(덤프가 끝나지 않음). 작업 종료 코드는 모두 통과면 0, 아니면 1, 입력 확인 실패면 2다
- 설정(temperature, 묶음 크기, 정밀도)이 다른 학습 폴더는 한 덤프 폴더에 넣을 수 없다

| 파일 | 내용 |
|---|---|
| `positions.npz` | 기사, game_id, ply, 합법수 구간, 기사 수 번호, 베이스 기준 regret, 새 국면 여부, 설정 |
| `base.npz`, `{모델 ID}.npz` | 합법수별 log π (모델 ID는 학습 폴더 이름) |
| `{모델 ID}.json`·`.txt` | 학습 기록 대조, 1순위 동률 국면 수, 환경, `adapter.pt` SHA-256, 기사별 시간 |
| `meta_{작업ID}.txt` | 대상, 호스트, git HEAD, GPU, torch, 폴더별 시작·끝, 판정 표 |

로컬로 가져올 때:

```bash
tar -czf runs/gpu/collect/dump_$(date +%Y%m%d_%H%M%S).tar.gz runs/gpu/dump runs/gpu/logs/dump_*.out
```

### 대국 (`submit_match.sh`)

평가 기준 문서 5절(주장 C 기력)의 C1(어댑터 대 베이스)·C2(모델 대 Stockfish) 짝 대국을 둔다 (Task #13). 오프닝 200개(`src/match/openings_200.json`)마다 색을 바꿔 2국을 둔다. 수는 π(temperature 0.02)에서 샘플링하고, Stockfish는 Stockfish 19, 1스레드, 노드 수 고정이다.

**Stockfish 설치** (한 번). 공식 리눅스 바이너리는 glibc 2.35를 요구해 이 서버에서 돌지 않는다. 그래서 로컬에서 같은 버전 소스로 정적 링크 빌드한 파일 하나(`stockfish-19-x86-64-avx2-static`, SHA-256 `1d65ab6d…65784632`)를 로컬과 서버가 함께 쓴다 (Task #13).

```bash
# 로컬 (개발 컨테이너, root): 빌드. 이미 있으면 건너뛴다
apt-get install -y build-essential && bash gpu_train/build_stockfish.sh
# 로컬 → 서버로 파일을 같은 경로에 옮긴다
scp runs/tools/stockfish-dist/stockfish-19-x86-64-avx2-static <서버>:<저장소>/runs/tools/stockfish-dist/
# 서버 (로그인 노드)
bash gpu_train/install_stockfish.sh
```

`install_stockfish.sh`는 CPU가 AVX2·BMI1을 지원하는지, 파일 SHA-256이 맞는지 확인하고 설치한다. 출력의 `id name Stockfish 19`와 `bench: 2497913`을 확인한다. bench는 공식 바이너리와 같은 값이다. 다르면 탐색이 로컬과 다르므로 진행하지 않는다. 계산 노드 CPU가 로그인 노드와 다를 수 있으므로, 대국·C4 작업 기록의 bench 줄도 확인한다.

**묶음 표기** `이름:모델:상대:노드수:오프닝` (상대가 `base`이면 노드수는 `-`). 결과는 `runs/gpu/match/{이름}/`에 쌓이고, 끝난 대국은 건너뛰므로 끊기면 같은 명령으로 다시 낸다. 같은 이름에 다른 설정을 주면 거부한다.

```bash
# site.env: 덤프와 같은 노드로 고정 (SBATCH_EXTRA=--nodelist=moana-u1), GPU 1개
SBATCH_DRY_RUN=1 bash gpu_train/submit_match.sh cal1_n100:base:sf:100:0-9
squeue -u $USER                                   # 작업 이름 match
tail -f runs/gpu/logs/match_<작업ID>.out
```

- Stockfish 프로세스 수는 할당 CPU − 1이다. CPU는 `MATCH_CPUS=8 bash gpu_train/submit_match.sh …`처럼 늘릴 수 있다 (없으면 `SBATCH_CPUS`)
- 동시 대국 수는 64가 기본이다 (`MATCH_CONCURRENT`)
- 작업 기록 `runs/gpu/match/meta_{작업ID}.txt`에 GPU, CPU, Stockfish 버전·SHA-256·명령어 집합·bench가 남는다

**순서** (평가 기준 문서 5.4절, Task #13 구현 계획서 해석 6):

| 순서 | 내용 | 명령 |
|---|---|---|
| 1 예비 보정 | 베이스 대 SF, 노드 수 5개 × 20국 (오프닝 0~9) | 아래 |
| 2 본 보정 | 예비 결과로 정한 노드 수 3개 × 100국 (오프닝 0~49) | 회수 뒤 안내 |
| 3 기준선 | C1 `R1`·`R8`·`R2` 대 베이스, C2 `base`·`R1`·`R8`·`R2` 대 SF (각 400국) | 기준 문서 정정 뒤 안내 |

```bash
# 1 예비 보정
bash gpu_train/submit_match.sh cal1_n100:base:sf:100:0-9 cal1_n300:base:sf:300:0-9 cal1_n1000:base:sf:1000:0-9   cal1_n3000:base:sf:3000:0-9 cal1_n10000:base:sf:10000:0-9
```

로컬로 가져올 때:

```bash
tar -czf runs/gpu/collect/match_$(date +%Y%m%d_%H%M%S).tar.gz runs/gpu/match runs/gpu/logs/match_*.out
```

### C4 수 품질 (`submit_quality.sh`)

S_val 13,846국면에서 Stockfish 최선수와 모델 1순위 수를 깊이 18로 평가한다 (Task #13, 평가 기준 문서 5.4절 C4). 모델 1순위 수는 덤프(`runs/gpu/dump/`)에서, FEN은 `data/processed/`의 val 기록에서 읽는다. GPU를 쓰지 않는다.

```bash
SBATCH_DRY_RUN=1 bash gpu_train/submit_quality.sh base R1 R8 R2
bash gpu_train/submit_quality.sh base R1 R8 R2
tail -f runs/gpu/logs/quality_<작업ID>.out
```

- 기본 CPU 16개(`QUALITY_CPUS`), 메모리 16G(`QUALITY_MEM`)다. 파티션이 GPU 요청을 요구하면 `QUALITY_GRES=gpu:1`을 붙인다
- 로컬 측정(1스레드)으로 깊이 18 탐색은 평균 0.53초다. 약 3만~4만 회이므로 16개면 1시간 안팎으로 본다
- 탐색 결과를 `best.jsonl`·`moves.jsonl`에 캐시한다. 끊기면 같은 명령으로 다시 내고, 모델을 더하면 새 수만 탐색한다

로컬로 가져올 때:

```bash
tar -czf runs/gpu/collect/quality_$(date +%Y%m%d_%H%M%S).tar.gz runs/gpu/quality runs/gpu/logs/quality_*.out
```

### 스타일 특성 라벨링 (`label.sbatch`, Task #16)

Stockfish로 합법수 전체의 특성을 계산한다. GPU를 쓰지 않는다. **이 서버는 GPU를 요청하지 않는 작업을 CPU 1개로 제한하므로** 라벨링은 로컬에서 실행한다. GPU를 요청해 제한을 피하지 않는다. 서버에서 CPU를 여러 개 쓰려면 먼저 관리자에게 허용을 받는다 (`submit_label.sh`).

```bash
# 로컬 컨테이너, 저장소 루트
bash gpu_train/label.sbatch pilot
LABEL_DEPTH=<확정한 깊이> bash gpu_train/label.sbatch label tal
```

- 조각(1,000국면)마다 저장한다. 끊기면 같은 명령으로 이어서 하고, 다 만들면 `data/processed/{기사}/features.npz`로 합친다
- 프로세스 수는 `LABEL_WORKERS`로 정한다 (기본: CPU 수)

### a₁·a₂ 측정 (`alpha.sbatch`, Task #16)

α > 0 학습(R3~R7, R9, R10)의 α를 정한다 (기준 문서 6.2절). 기사마다 136M 베이스에 새 LoRA를 붙이고, train 32국면 배치 50개(seed 1)에서 ‖∇L_imit‖와 ‖∇L_style‖를 따로 잰다. α_p(r) = r · 평균‖∇L_imit‖ / 평균‖∇L_style‖이고, a₁(r = 0.3)과 a₂(r = 1.0)는 세 기사 값의 중앙값이다.

```bash
bash gpu_train/check_inputs.sh            # 특성 캐시 3개를 포함해 "입력 확인 통과: 20개"
bash gpu_train/submit_alpha.sh            # 인자 없음
cat runs/gpu/logs/alpha_*.out             # 끝에 "a₁ = …, a₂ = … (세 기사 중앙값)"
```

- 입력: q 캐시와 특성 캐시(`features.npz`, 5절 입력), `style/norm.json`, `style/w_{기사}.json`(git)
- 학습과 같은 설정이다: rank 16, LoRA alpha 32, temperature 0.02, 합법수 한도 128, CUDA면 bfloat16
- 결과 `runs/gpu/alpha/alpha.json`을 로컬로 가져와 `mydocs/test_result/`에 정리한다. 값은 α > 0 학습 전에 기준 문서에 정정으로 기록하고 `runs.py`에 넣는다 (11절)

### 스타일 항 v2 파일럿 (P1~P6, Task #20)

새 분할 `data/split20/`으로 1 epoch를 학습한다. P1·P2는 α = 0, P3·P4는 κ = 0, P5·P6은 κ = 1이고, 앞이 탈, 뒤가 스미슬로프다 (학습 가이드 "스타일 항 v2").

```bash
python -m src.style.split                      # 분할 생성. "style/split20.json과 같다"가 나와야 한다
bash gpu_train/submit.sh smoke_target          # 50갱신. 50갱신 평균 이동량 길이 ≤ 0.005인지 본다
for r in P1 P2 P3 P4 P5 P6; do bash gpu_train/submit.sh $r; done
DUMP_DATA_ROOT=data/split20 DUMP_OUT=runs/gpu/dump20 \
  bash gpu_train/submit_dump.sh runs/gpu/P1 runs/gpu/P2 runs/gpu/P3 runs/gpu/P4 runs/gpu/P5 runs/gpu/P6
```

- 덤프 폴더는 반드시 새로 쓴다 (`dump20`). 기존 `runs/gpu/dump`는 기존 val의 자료다
- 서버 실측 (RTX A2000, 2026-12-20~21): 학습은 탈 약 2시간 30분(2,234갱신), 스미슬로프 약 2시간 50분(2,613갱신), 여섯 개 약 16시간이다. 덤프는 여섯 모델에 4시간 4분이다
- 회수: 학습 폴더(`checkpoint.pt` 제외), 학습·덤프 작업 로그, `dump20`을 경로 그대로 한 파일로 묶는다. Task #20에서 쓴 명령은 `mydocs/test_result/task_m100_20_test.md` 1절에 있다
- 로컬 판단: `python -m src.eval.pilot20` → `runs/eval/task20/pilot.json`, `pilot.md`. GPU가 필요 없다

## 10. 문제 해결

| 증상 | 원인과 조치 |
|---|---|
| `입력 확인 실패`, 작업 종료 코드 2 | 입력 파일이 다르거나 없다. `fetch_inputs.sh`를 다시 실행하거나 그 파일을 다시 옮긴 뒤 `check_inputs.sh`로 확인한다 (5절) |
| `Hugging Face 토큰이 없다` | 서버에서 `hf auth login`을 하지 않았다 (5절) |
| `401`, `403`, `Repository Not Found` (받기) | 토큰이 그 저장소를 읽을 수 없다. 비공개 저장소는 권한이 없어도 "없다"로 나온다. fine-grained 토큰의 저장소 권한과 `inputs.hf`의 `HF_REPO`를 확인한다 |
| `Revision Not Found` | `inputs.hf`의 `HF_REVISION`이 저장소에 없다. 로컬에서 올린 뒤 `inputs.hf`를 커밋·push했는지, 서버에서 `git pull`했는지 본다 |
| `…의 gpu_train/inputs.sha256가 git의 …와 다르다` | `inputs.hf`와 `inputs.sha256`이 서로 다른 커밋에서 왔다. 로컬에서 `upload_inputs.sh`를 다시 실행하고 두 파일을 함께 커밋한다 |
| `setup_env.sh`에서 `THESE PACKAGES DO NOT MATCH THE HASHES` | 내려받는 중 파일이 손상됐다 (로컬 시험에서 한 번 났다). 그대로 다시 실행한다. 되풀이되면 프록시·미러 설정을 확인한다 |
| `conda 환경 chess-train 활성화 실패` | `CONDA_SH` 경로가 틀렸거나 환경을 아직 만들지 않았다. `setup_env.sh`를 먼저 실행한다 |
| `site.env의 REPO_DIR(…)가 이 저장소(…)와 다르다` | `REPO_DIR`를 `pwd -P` 값으로 고친다 |
| `이미 대기 중이거나 실행 중이다` | 같은 학습이 이미 있다. `squeue -u $USER`로 확인한다 |
| `…의 α가 아직 없다` | `runs.py`에서 α가 `None`인 학습이다 (11절). 지금 정의에는 없다. R3~R10에서 나오면 서버 코드가 오래된 것이니 `git pull`한다 (학습이 돌고 있지 않을 때) |
| 작업이 `PD`에서 움직이지 않음 | `squeue`의 사유(`Resources`, `Priority`, `QOSMaxJobsPerUserLimit` 등)를 본다. 파티션·QoS·`SBATCH_TIME` 한도를 확인한다 |
| `다음 작업 예약 실패` | 이 서버가 작업 안에서의 제출을 막았을 수 있다. 작업 출력의 sbatch 오류를 본다. 막혀 있으면 `SBATCH_TIME`을 학습 1회보다 길게 잡거나, 끊길 때마다 `submit.sh`로 다시 제출한다 |
| `앞 작업 동안 체크포인트가 전진하지 않았다` | 앞 작업이 체크포인트를 남기기 전에 끝났다. 앞 작업의 출력과 기록에서 이유를 찾는다. 예: 시작 직후 오류, `SBATCH_TIME`이 너무 짧음. 고친 뒤 다시 제출한다 |
| `CUDA out of memory` | 로컬 12GB에서는 GPU 전체 최대가 약 6.3 GiB였다. 이보다 작은 GPU면 `runs.py`의 그 학습 `extra`에 `--max-moves-per-forward`를 낮춰 넣는다. 주의할 점이 셋 있다. ① 처음 값과 다르면 재개가 거부된다. 출력 폴더를 비우고 새로 시작한다. ② 테스트 `test_matches_existing_adapter_config`가 기존 어댑터 설정과 달라졌다고 실패한다. 이유를 결과 기록에 적고 테스트를 고친다. ③ 바꾼 값은 결과 기록에도 적는다 |
| `CUDA out of memory` (270M) | 최대 묶음은 국면 하나의 합법수로 정해져 한도를 낮춰도 줄지 않는다 (7.1절). 재시도도 같은 갱신에서 실패할 수 있다. `gpu_{ID}.log`와 작업 출력을 남기고 대책(#15)을 정한다 |
| 로컬 Windows에서 `upload_inputs.sh` 실패: `conda activate` 오류, `FileNotFoundError`(SSL), `UnicodeDecodeError`(cp949) | 11절 끝의 설명을 본다 |
| `체크포인트의 설정이 지금 인자와 다르다` | 학습 도중 `runs.py`나 코드가 바뀌었다. 바꾸기 전 커밋으로 돌아가거나, 폴더를 비우고 새로 시작한다 |
| `수정 전 데이터 순서 방식의 체크포인트다` | Task #5 전 코드가 남긴 체크포인트다. `runs/gpu/`에서는 나오지 않아야 한다. 폴더를 비우고 새로 시작한다 |
| `CUDA error: … unspecified launch failure` 등 학습 도중 오류 | 자동으로 다시 시도한다 (7절). 되풀이되면 작업 출력의 오류 전문을 결과 기록에 남긴다 |
| 처리량이 갑자기 수십 배 느려짐 | GPU 메모리가 넘친 상태일 수 있다. `gpu_{ID}.log`의 메모리를 본다 (학습 가이드 6절) |

## 11. 학습 추가와 입력 갱신

R3~R7, R9, R10의 α는 Task #18에서 `runs.py`에 넣었다 (`A1` = 2.53933, `A2` = 8.46444, 기준 문서 6.2절). 학습을 더할 때는 로컬에서 다음을 하고 `devel`에 올린 뒤, 서버에서 `git pull`해서 제출한다.

1. `gpu_train/runs.py`의 `RUNS`에 학습을 더한다. α를 아직 정하지 않았으면 `None`으로 두면 제출이 거부된다. 옵션이 더 필요하면 `extra`에 넣는다.
2. `tests/test_gpu_train.py`에 기대 설정을 검사하는 테스트를 더한다.
3. `pytest`가 통과하는지 본다.
4. 서버에서 `python -m gpu_train.runs list`로 "가능"이 됐는지 확인하고 제출한다.

- **실행 중인 학습이 있을 때는 `git pull`하지 않는다** (2절). 이어 가는 작업이 새 코드로 돌게 된다.
- 입력 파일이 바뀌면(예: 특성 캐시 추가) 다음 순서로 갱신한다. 1~5는 로컬, 6은 서버에서 한다. 처음 올릴 때도 3~4를 한다.
  1. `make_manifest.sh` 안의 파일 목록을 고친다
  2. `bash gpu_train/make_manifest.sh`로 `inputs.sha256`을 다시 만든다
  3. `bash gpu_train/upload_inputs.sh 저장소ID`로 새로 올린다. `inputs.hf`의 리비전과 태그가 바뀐다
  4. `inputs.sha256`과 `inputs.hf`를 함께 커밋하고 `devel`에 올린다
  5. 5절 직접 전송의 rsync 목록도 고친다
  6. 서버에서 학습이 돌고 있지 않을 때 `git pull` 후 `fetch_inputs.sh`
- **로컬 Windows(Git Bash)에서 올릴 때** (Task #14에서 확인):

  ```bash
  source /c/ProgramData/miniconda3/etc/profile.d/conda.sh   # conda init bash를 하지 않은 Git Bash
  conda activate hf-tools
  export SSL_CERT_FILE="C:/Users/<사용자>/.conda/envs/hf-tools/Library/ssl/cacert.pem"   # 활성화가 없는 경로로 설정한다. 반드시 활성화 뒤에
  bash gpu_train/upload_inputs.sh 저장소ID
  ```

  `UnicodeDecodeError: 'cp949'`는 스크립트가 파일 인코딩을 지정하지 않아 생기던 것으로 2026-11-30에 고쳤다. 옛 코드라면 `export PYTHONUTF8=1`을 붙인다
