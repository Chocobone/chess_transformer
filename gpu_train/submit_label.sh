#!/bin/bash
# 스타일 특성 파일럿·라벨링 작업(label.sbatch)을 sbatch로 제출한다 (Task #16). GPU를 쓰지 않으므로 기본으로 --gres를 붙이지 않는다.
# 사용: bash gpu_train/submit_label.sh pilot
#       LABEL_DEPTH=10 bash gpu_train/submit_label.sh label tal karpov smyslov   (기사마다 작업 하나)
#       SBATCH_DRY_RUN=1 bash gpu_train/submit_label.sh pilot   (제출하지 않고 sbatch 명령만 출력)
# 주의: 이 서버는 GPU를 요청하지 않는 작업을 CPU 1개로 제한한다 (기본 16개는 거부된다). GPU를 쓰지 않는 작업이므로
#       GPU를 요청해 제한을 피하지 않는다. 라벨링은 로컬에서 label.sbatch를 직접 실행한다 (gpu_train/README.md 9절)
# 환경변수: LABEL_CPUS (기본 16, Stockfish 프로세스 수), LABEL_MEM (기본 16G),
#           LABEL_GRES (관리자가 허용한 경우에만), LABEL_TIME (없으면 site.env의 SBATCH_TIME),
#           LABEL_DEPTH (label에서 필수)
set -euo pipefail
cd "$(dirname "$0")/.."

usage() { echo "사용: bash gpu_train/submit_label.sh pilot | label 기사 [...]" >&2; exit 1; }
mode=${1:-}
[ -n "$mode" ] && shift || usage
case "$mode" in
  pilot) [ $# -eq 0 ] || usage ;;
  label)
    [ $# -ge 1 ] || usage
    [[ "${LABEL_DEPTH:-}" =~ ^[0-9]+$ ]] || { echo "LABEL_DEPTH가 없거나 숫자가 아니다 (파일럿으로 정한 깊이)" >&2; exit 1; }
    declare -A seen=()
    for player in "$@"; do
      case "$player" in tal|karpov|smyslov) ;; *) echo "없는 기사다: $player" >&2; exit 1 ;; esac
      [ -z "${seen[$player]:-}" ] || { echo "기사 $player가 겹친다" >&2; exit 1; }
      seen[$player]=1
    done ;;
  *) usage ;;
esac

site_env=${SITE_ENV:-gpu_train/site.env}
[ -f "$site_env" ] || { echo "$site_env가 없다. site.env.example을 복사해 채운다" >&2; exit 1; }
source "$site_env"
[ -n "${REPO_DIR:-}" ] || { echo "$site_env의 REPO_DIR가 비어 있다" >&2; exit 1; }

submit() {   # 작업 이름, label.sbatch 인자...
  local name=$1; shift
  local opts=(--job-name="$name" --output="runs/gpu/logs/%x_%j.out" --chdir="$REPO_DIR")
  [ -n "${SBATCH_PARTITION:-}" ] && opts+=(--partition="$SBATCH_PARTITION")
  [ -n "${SBATCH_ACCOUNT:-}" ] && opts+=(--account="$SBATCH_ACCOUNT")
  [ -n "${SBATCH_QOS:-}" ] && opts+=(--qos="$SBATCH_QOS")
  [ -n "${LABEL_GRES:-}" ] && opts+=(--gres="$LABEL_GRES")
  local time_limit=${LABEL_TIME:-${SBATCH_TIME:-}}
  [ -n "$time_limit" ] && opts+=(--time="$time_limit")
  opts+=(--cpus-per-task="${LABEL_CPUS:-16}" --mem="${LABEL_MEM:-16G}")
  # shellcheck disable=SC2206
  [ -n "${SBATCH_EXTRA:-}" ] && opts+=($SBATCH_EXTRA)
  opts+=(--export="ALL,LABEL_DEPTH=${LABEL_DEPTH:-}")
  local cmd=(sbatch --parsable "${opts[@]}" gpu_train/label.sbatch "$@")
  if [ "${SBATCH_DRY_RUN:-0}" = 1 ]; then
    printf '%q ' "${cmd[@]}"; echo
    return
  fi
  local queued
  queued=$(squeue -h -u "${USER:-$(id -un)}" -n "$name" -o "%i %T")
  if [ -n "$queued" ]; then
    echo "$name 작업이 이미 대기 중이거나 실행 중이다: $queued" >&2
    return 1
  fi
  local jobid
  jobid=$("${cmd[@]}")
  echo "제출: $name 작업 ${jobid%%;*} (로그 runs/gpu/logs/${name}_${jobid%%;*}.out, 결과 runs/style/)" >&2
  echo "${jobid%%;*}"
}

if [ "${SBATCH_DRY_RUN:-0}" != 1 ]; then
  if [ "$(cd "$REPO_DIR" 2>/dev/null && pwd -P)" != "$(pwd -P)" ]; then
    echo "$site_env의 REPO_DIR($REPO_DIR)가 이 저장소($(pwd -P))와 다르다" >&2
    exit 1
  fi
  mkdir -p runs/gpu/logs
fi

if [ "$mode" = pilot ]; then
  submit style_pilot pilot
else
  for player in "$@"; do
    submit "style_label_$player" label "$player"
  done
fi
