#!/bin/bash
#SBATCH --output=runs/gpu/logs/%x_%j.out
# 스타일 특성 파일럿·라벨링 작업 본문 (Task #16). 제출은 gpu_train/submit_label.sh가 한다.
#   준비 → Stockfish 확인 → 기록 → python scripts/label_features.py
# 사용: bash gpu_train/label.sbatch pilot   |   bash gpu_train/label.sbatch label 기사
# GPU를 쓰지 않는다. label은 끝난 조각을 건너뛰므로, 끊기면 같은 명령으로 다시 낸다. 조각을 다 만들면 merge까지 한다.
# 종료 코드: 0 끝남, 1 실패, 2 준비 실패
#
# 환경변수
#   SITE_ENV       설정 파일 (기본 gpu_train/site.env)
#   LABEL_DEPTH    깊은 탐색 깊이 (label에서는 필수. 단계 2의 파일럿으로 정한 값)
#   LABEL_WORKERS  Stockfish 프로세스 수 (기본: 할당 CPU 수)
set -uo pipefail

usage() { echo "사용: bash gpu_train/label.sbatch pilot | label 기사" >&2; exit 1; }
mode=${1:-}
case "$mode" in
  pilot) [ $# -eq 1 ] || usage ;;
  label) [ $# -eq 2 ] || usage ;;
  *) usage ;;
esac
in_slurm=0
if [ -n "${SLURM_JOB_ID:-}" ]; then
  in_slurm=1
else
  cd "$(dirname "$0")/.." || exit 1
fi

site_env=${SITE_ENV:-gpu_train/site.env}
if [ -f "$site_env" ]; then
  source "$site_env"
elif [ $in_slurm = 1 ]; then
  echo "$PWD/$site_env가 없다" >&2; exit 2
fi
if [ -n "${CONDA_SH:-}" ]; then
  set +u
  source "$CONDA_SH" && conda activate "$CONDA_ENV" || { echo "conda 환경 $CONDA_ENV 활성화 실패" >&2; exit 2; }
  set -u
fi

sf=runs/tools/stockfish/stockfish
[ -x "$sf" ] || { echo "$sf가 없다. bash gpu_train/install_stockfish.sh로 설치한다" >&2; exit 2; }
if [ "$mode" = label ] && [ -z "${LABEL_DEPTH:-}" ]; then
  echo "LABEL_DEPTH가 없다 (파일럿으로 정한 깊이)" >&2; exit 2
fi

out=runs/style
mkdir -p "$out" runs/gpu/logs
jobid=${SLURM_JOB_ID:-local_$(date '+%Y%m%d_%H%M%S')}
meta=$out/meta_${mode}_${jobid}.txt
cpus=${SLURM_CPUS_PER_TASK:-$(nproc)}
workers=${LABEL_WORKERS:-$cpus}

{
  echo "작업: $*  깊이: ${LABEL_DEPTH:-}  프로세스: $workers"
  echo "시작: $(date '+%F %T')"
  echo "호스트: $(hostname)  작업 ID: $jobid  노드: ${SLURM_JOB_NODELIST:-}  CPU: $cpus"
  echo "git HEAD: $(git rev-parse HEAD 2>/dev/null || echo '(git 없음)')"
  echo "git status --porcelain (비어 있으면 미커밋 변경 없음):"
  git status --porcelain 2>/dev/null | sed 's/^/  /'
  echo "CPU: $(lscpu 2>/dev/null | grep -m1 'Model name' | sed 's/.*: *//')"
  echo "Stockfish: $(printf 'uci\nquit\n' | "$sf" | grep '^id name')  SHA-256 $(sha256sum "$(realpath "$sf")" | cut -d' ' -f1)"
  echo "Stockfish bench: $("$sf" bench 2>&1 | grep -E '^Nodes searched' | sed 's/.*: *//') (로컬 2497913과 같아야 한다)"
} >> "$meta"

rc=0
if [ "$mode" = pilot ]; then
  # 프로세스 1, 4, 전체로 속도를 잰다
  list="1 4 $workers"
  python -u scripts/label_features.py pilot --workers $list 2>&1 | tee -a "$out/pilot_${jobid}.txt"
  rc=${PIPESTATUS[0]}
else
  python -u scripts/label_features.py label --player "$2" --depth "$LABEL_DEPTH" --workers "$workers" \
    2>&1 | tee -a "$out/label_$2_${jobid}.txt"
  rc=${PIPESTATUS[0]}
  if [ "$rc" = 0 ]; then
    python -u scripts/label_features.py merge --player "$2" 2>&1 | tee -a "$out/label_$2_${jobid}.txt"
    rc=${PIPESTATUS[0]}
  fi
fi
echo "=== $(date '+%F %T') 끝: 종료 코드 $rc" | tee -a "$meta"
[ "$rc" = 0 ] || exit 1
