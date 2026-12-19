#!/bin/bash
# a₁·a₂ 기울기 측정(alpha.sbatch)을 sbatch로 제출한다. site.env의 Slurm 값으로 옵션을 붙이고, 빈 값은 옵션을 붙이지 않는다.
# 사용: bash gpu_train/submit_alpha.sh
#       SBATCH_DRY_RUN=1 bash gpu_train/submit_alpha.sh   (제출하지 않고 sbatch 명령만 출력)
# 옵션을 붙이는 방식은 submit_dump.sh와 같다. 인자는 받지 않는다 (세 기사, 기준 문서 6.2절의 설정).
# SITE_ENV로 설정 파일 경로를 바꿀 수 있다 (기본 gpu_train/site.env).
set -euo pipefail
cd "$(dirname "$0")/.."

[ $# -eq 0 ] || { echo "사용: bash gpu_train/submit_alpha.sh (인자 없음)" >&2; exit 1; }
site_env=${SITE_ENV:-gpu_train/site.env}
[ -f "$site_env" ] || { echo "$site_env가 없다. site.env.example을 복사해 채운다" >&2; exit 1; }
source "$site_env"
[ -n "${REPO_DIR:-}" ] || { echo "$site_env의 REPO_DIR가 비어 있다" >&2; exit 1; }

opts=(--job-name=alpha --output="runs/gpu/logs/%x_%j.out" --chdir="$REPO_DIR")
[ -n "${SBATCH_PARTITION:-}" ] && opts+=(--partition="$SBATCH_PARTITION")
[ -n "${SBATCH_ACCOUNT:-}" ] && opts+=(--account="$SBATCH_ACCOUNT")
[ -n "${SBATCH_QOS:-}" ] && opts+=(--qos="$SBATCH_QOS")
[ -n "${SBATCH_GRES:-}" ] && opts+=(--gres="$SBATCH_GRES")
[ -n "${SBATCH_TIME:-}" ] && opts+=(--time="$SBATCH_TIME")
[ -n "${SBATCH_CPUS:-}" ] && opts+=(--cpus-per-task="$SBATCH_CPUS")
[ -n "${SBATCH_MEM:-}" ] && opts+=(--mem="$SBATCH_MEM")
# shellcheck disable=SC2206  # 공백으로 나눠 여러 옵션으로 넘긴다
[ -n "${SBATCH_EXTRA:-}" ] && opts+=($SBATCH_EXTRA)
cmd=(sbatch --parsable "${opts[@]}" gpu_train/alpha.sbatch)

if [ "${SBATCH_DRY_RUN:-0}" = 1 ]; then
  printf '%q ' "${cmd[@]}"; echo
  exit 0
fi

# REPO_DIR가 이 저장소가 아니면 로그와 결과가 다른 곳에 쌓인다
if [ "$(cd "$REPO_DIR" 2>/dev/null && pwd -P)" != "$(pwd -P)" ]; then
  echo "$site_env의 REPO_DIR($REPO_DIR)가 이 저장소($(pwd -P))와 다르다" >&2
  exit 1
fi

mkdir -p runs/gpu/logs
jobid=$("${cmd[@]}")
jobid=${jobid%%;*}   # --parsable은 "작업ID;클러스터"로 줄 수 있다
echo "제출: a₁·a₂ 측정 작업 $jobid (로그 runs/gpu/logs/alpha_${jobid}.out, 결과 runs/gpu/alpha/)" >&2
echo "$jobid"
