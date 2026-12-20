"""학습 정의 R1~R10, seed 0 대조군 R1s0·R2s0·R8s0, smoke·smoke_alpha, 270M 정의. 학습 ID를 `src.train.train` 명령으로 바꾼다.

설정은 기준 문서 `mydocs/tech/evaluation_criteria.md` 8.1절을 따른다.
파일럿 P1~P6과 smoke_target은 스타일 항 v2다 (Task #20, `mydocs/tech/style_term_v2.md`). 학습 자료는 `data/split20/`이다.
270M 정의(`*_270M`)는 기준 문서 밖의 보조 실험이다 (Task #14). 136M 짝과 베이스·합법수 한도만 다르다.
작업 스크립트(`train.sbatch`)는 ID만 받고 인자는 모두 여기서 만든다.

    python -m gpu_train.runs list
    python -m gpu_train.runs args R1
    python -m gpu_train.runs out R1
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

OUT_ROOT = "runs/gpu"
BASE_136M = "base_model/136M.pt"
BASE_270M = "base_model/270M.pt"
# 스타일 항 가중치. 기준 문서 6.2절에 고정한 값 (Task #16, 2026-12-14). 세 기사 중앙값이다
A1 = 2.53933  # r = 0.3
A2 = 8.46444  # r = 1.0
# 스타일 항 v2의 고정값 (설계 문서 5.3절)
ETA, VMAX = "0.003", "2.53933"
SPLIT20 = "data/split20"
# A2000(6 GB)에서 270M 학습의 합법수 한도. 한도는 기울기 누적 단위만 바꾸고 학습 결과는 같다 (학습 가이드 6절)
MAX_MOVES_270M = 48

# 8.1절의 공통 설정. train.py 기본값이 바뀌어도 학습이 달라지지 않도록 모두 적는다.
COMMON: tuple[tuple[str, str], ...] = (
    ("--base", BASE_136M),  # Run.base로 바뀐다
    ("--rank", "16"),
    ("--lora-alpha", "32"),
    ("--lr", "1e-4"),
    ("--epochs", "3"),
    ("--batch-positions", "32"),
    ("--temperature", "0.02"),
    ("--tau", "0.02"),
    ("--gamma", "0"),
    ("--eval-every", "1000"),
    ("--checkpoint-every", "200"),
    ("--num-workers", "2"),
)


SMOKE_EXTRA = ("--max-steps", "50", "--eval-every", "25", "--eval-positions", "500")
PILOT_EXTRA = ("--epochs", "1")


@dataclass(frozen=True)
class Run:
    run_id: str
    player: str
    alpha: float | None  # None: 특성 구현 전이라 α가 정해지지 않았다
    lam: float = 1.0
    seed: int = 1
    role: str = ""
    extra: tuple[str, ...] = ()  # COMMON 뒤에 붙는다. 같은 옵션이면 뒤쪽 값이 쓰인다
    base: str = BASE_136M  # COMMON의 --base 값을 바꾼다
    max_moves: int | None = None  # --max-moves-per-forward. None이면 train.py 기본값(128)
    data_root: str | None = None  # --data-dir의 상위 폴더. None이면 data/processed
    kappa: float | None = None  # 스타일 항 v2의 κ. None이면 v2를 쓰지 않는다


RUNS: dict[str, Run] = {run.run_id: run for run in (
    Run("R1", "tal", 0.0, role="α = 0. 잡음 바닥, D 기준선"),
    Run("R2", "smyslov", 0.0, role="α = 0. 잡음 바닥, D 기준선"),
    Run("R8", "karpov", 0.0, role="α = 0. 잡음 바닥, D 기준선"),
    # 잡음 바닥 쌍의 다른 쪽. 대응하는 R와 seed만 다르다 (Task #11)
    Run("R1s0", "tal", 0.0, seed=0, role="α = 0, seed 0. R1과 잡음 바닥 쌍"),
    Run("R2s0", "smyslov", 0.0, seed=0, role="α = 0, seed 0. R2와 잡음 바닥 쌍"),
    Run("R8s0", "karpov", 0.0, seed=0, role="α = 0, seed 0. R8과 잡음 바닥 쌍"),
    Run("R3", "tal", A1, role="α = a₁"),
    Run("R4", "tal", A2, role="α = a₂ (주 결과)"),
    Run("R5", "smyslov", A1, role="α = a₁"),
    Run("R6", "smyslov", A2, role="α = a₂ (주 결과)"),
    Run("R9", "karpov", A1, role="α = a₁"),
    Run("R10", "karpov", A2, role="α = a₂ (주 결과)"),
    Run("R7", "tal", A2, lam=0.0, role="α = a₂, λ = 0. 기력 항 ablation"),
    Run("smoke", "tal", 0.0, role="서버 확인용 50 갱신",
        extra=SMOKE_EXTRA),
    # α > 0 서버 확인·메모리 실측용 (Task #18). R4와 갱신 수·평가 설정만 다르다
    Run("smoke_alpha", "tal", A2, role="α = a₂ 서버 확인용 50 갱신", extra=SMOKE_EXTRA),
    # 270M 보조 실험 (Task #14). 짝인 136M 정의와 베이스·합법수 한도만 다르다
    Run("R1_270M", "tal", 0.0, role="270M, α = 0. R1의 270M 짝", base=BASE_270M, max_moves=MAX_MOVES_270M),
    Run("R2_270M", "smyslov", 0.0, role="270M, α = 0. R2의 270M 짝", base=BASE_270M, max_moves=MAX_MOVES_270M),
    Run("R8_270M", "karpov", 0.0, role="270M, α = 0. R8의 270M 짝", base=BASE_270M, max_moves=MAX_MOVES_270M),
    Run("smoke_270M", "tal", 0.0, role="270M 서버 확인·메모리 실측용 50 갱신", base=BASE_270M,
        max_moves=MAX_MOVES_270M, extra=SMOKE_EXTRA),
    # 스타일 항 v2 파일럿 (Task #20). 1 epoch, 새 분할. 나머지는 R1과 같다
    Run("P1", "tal", 0.0, role="v2 파일럿. α = 0 대조군", extra=PILOT_EXTRA, data_root=SPLIT20),
    Run("P2", "smyslov", 0.0, role="v2 파일럿. α = 0 대조군", extra=PILOT_EXTRA, data_root=SPLIT20),
    Run("P3", "tal", 0.0, role="v2 파일럿. κ = 0", extra=PILOT_EXTRA, data_root=SPLIT20, kappa=0.0),
    Run("P4", "smyslov", 0.0, role="v2 파일럿. κ = 0", extra=PILOT_EXTRA, data_root=SPLIT20, kappa=0.0),
    Run("P5", "tal", 0.0, role="v2 파일럿. κ = 1", extra=PILOT_EXTRA, data_root=SPLIT20, kappa=1.0),
    Run("P6", "smyslov", 0.0, role="v2 파일럿. κ = 1", extra=PILOT_EXTRA, data_root=SPLIT20, kappa=1.0),
    Run("smoke_target", "tal", 0.0, role="v2 서버 확인용 50 갱신. P5와 갱신 수·평가 설정만 다르다",
        extra=PILOT_EXTRA + SMOKE_EXTRA, data_root=SPLIT20, kappa=1.0),
)}


def get_run(run_id: str) -> Run:
    if run_id not in RUNS:
        raise KeyError(f"알 수 없는 학습 ID {run_id!r}. 가능한 값: {', '.join(RUNS)}")
    return RUNS[run_id]


def out_dir(run_id: str) -> str:
    return f"{OUT_ROOT}/{get_run(run_id).run_id}"


def train_args(run_id: str) -> list[str]:
    """`python -u -m src.train.train ...` 명령. 항상 --resume을 붙인다."""
    run = get_run(run_id)
    if run.alpha is None:
        raise ValueError(f"{run_id}의 α가 아직 없다. 특성 구현 이슈에서 α를 정한 뒤 gpu_train/runs.py에 적는다")
    args = ["python", "-u", "-m", "src.train.train", "--player", run.player, "--out", out_dir(run_id)]
    for option, value in COMMON:
        args += [option, run.base if option == "--base" else value]
    if run.max_moves is not None:
        args += ["--max-moves-per-forward", str(run.max_moves)]
    if run.data_root is not None:
        args += ["--data-dir", f"{run.data_root}/{run.player}"]
    if run.kappa is not None:
        args += ["--style-target", f"style/target20_{run.player}.json", "--kappa", repr(run.kappa),
                 "--style-eta", ETA, "--style-vmax", VMAX]
    args += ["--alpha", repr(run.alpha), "--lam", repr(run.lam), "--seed", str(run.seed), *run.extra, "--resume"]
    return args


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GPU 서버 학습 정의")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="학습 ID 목록")
    for name in ("args", "out"):
        sub.add_parser(name).add_argument("run_id")
    ns = parser.parse_args(argv)

    try:
        if ns.command == "list":
            print(f"{'ID':<10} {'기사':<8} {'α':<6} {'λ':<4} {'seed':<4} {'실행':<4} {'베이스':<6} 역할")
            for run in RUNS.values():
                alpha = "미정" if run.alpha is None else f"{run.alpha:g}"
                ready = "가능" if run.alpha is not None else "불가"
                base = run.base.rsplit("/", 1)[-1].removesuffix(".pt")
                print(f"{run.run_id:<10} {run.player:<8} {alpha:<6} {run.lam:<4g} {run.seed:<4} {ready:<4} {base:<6} {run.role}")
        elif ns.command == "args":
            print(" ".join(train_args(ns.run_id)))
        else:
            print(out_dir(ns.run_id))
    except (KeyError, ValueError) as error:
        print(f"오류: {error.args[0]}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
