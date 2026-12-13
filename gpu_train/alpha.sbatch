#!/bin/bash
#SBATCH --output=runs/gpu/logs/%x_%j.out
# a₁·a₂ 기울기 측정(scripts/measure_alpha.py)의 작업 본문. 제출은 gpu_train/submit_alpha.sh가 한다.
#   입력 확인 → 기록 → 세 기사 측정 → alpha.json
# Slurm 밖에서도 실행할 수 있다: bash gpu_train/alpha.sbatch
# 종료 코드: 0 완료, 1 측정 중 오류, 2 입력 확인 실패
#
# 환경변수 (모두 선택)
#   SITE_ENV                설정 파일 (기본 gpu_train/site.env)
#   ALPHA_OUT               결과 폴더 (기본 runs/gpu/alpha)
#   ALPHA_ARGS              measure_alpha.py에 더 넘길 인자 (테스트용. 예: "--batches 2 --device cpu")
#   ALPHA_SKIP_INPUT_CHECK  1이면 check_inputs.sh를 건너뛴다 (테스트 전용)
set -uo pipefail

in_slurm=0
if [ -n "${SLURM_JOB_ID:-}" ]; then
  in_slurm=1   # sbatch는 스크립트를 복사해 돌리므로 위치 대신 --chdir(저장소 루트)를 믿는다
else
  cd "$(dirname "$0")/.." || exit 1
fi

# ── 준비 ──────────────────────────────────────────────
site_env=${SITE_ENV:-gpu_train/site.env}
if [ -f "$site_env" ]; then
  source "$site_env"
elif [ $in_slurm = 1 ]; then
  echo "$PWD/$site_env가 없다" >&2; exit 1
fi
if [ -n "${CONDA_SH:-}" ]; then
  set +u   # conda 스크립트는 정의되지 않은 변수를 참조한다
  source "$CONDA_SH" && conda activate "$CONDA_ENV" || { echo "conda 환경 $CONDA_ENV 활성화 실패" >&2; exit 1; }
  set -u
fi

if [ "${ALPHA_SKIP_INPUT_CHECK:-0}" = 1 ]; then
  echo "입력 확인을 건너뛴다 (ALPHA_SKIP_INPUT_CHECK=1, 테스트 전용)"
else
  bash gpu_train/check_inputs.sh || exit 2
fi

out=${ALPHA_OUT:-runs/gpu/alpha}
mkdir -p "$out"
jobid=${SLURM_JOB_ID:-local_$(date '+%Y%m%d_%H%M%S')}
meta=$out/meta_${jobid}.txt
# shellcheck disable=SC2206  # 공백으로 나눠 여러 인자로 넘긴다
cmd=(python -u scripts/measure_alpha.py --out "$out/alpha.json" ${ALPHA_ARGS:-})

# ── 기록 ──────────────────────────────────────────────
{
  echo "a₁·a₂ 측정"
  echo "시작: $(date '+%F %T')"
  echo "호스트: $(hostname)"
  echo "작업 ID: $jobid  노드: ${SLURM_JOB_NODELIST:-}"
  echo "git HEAD: $(git rev-parse HEAD 2>/dev/null || echo '(git 없음)')"
  echo "git status --porcelain (비어 있으면 미커밋 변경 없음):"
  git status --porcelain 2>/dev/null | sed 's/^/  /'
  echo "GPU: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo '(nvidia-smi 없음)')"
  echo "torch: $(python -c "import torch; print(torch.__version__, '| CUDA', torch.version.cuda, '| GPU 보임', torch.cuda.is_available())")"
  echo "명령: ${cmd[*]}"
} >> "$meta"

# ── GPU 사용량 (60초마다) ───────────────────────────────
if command -v nvidia-smi > /dev/null; then
  ( while :; do
      echo "$(date '+%F %T'), $(nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader)"
      sleep 60
    done ) >> "$out/gpu_${jobid}.log" 2>&1 &
  monitor=$!
  trap 'kill $monitor 2>/dev/null' EXIT
fi

# ── 측정 ──────────────────────────────────────────────
"${cmd[@]}" 2>&1 | tee "$out/alpha_${jobid}.txt"
rc=${PIPESTATUS[0]}
echo "=== $(date '+%F %T') 끝: 종료 코드 $rc" | tee -a "$meta"
[ $rc = 0 ] || exit 1
