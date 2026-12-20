"""회수한 학습 폴더를 학습 정의(`gpu_train/runs.py`)와 대조한다 (Task #18).

    python -m gpu_train.check_run R4                    # runs/gpu/R4
    python -m gpu_train.check_run R4 --dir 다른/폴더

확인하는 것 (판정 지표는 내지 않는다):
- `config.json`의 학습 설정이 `runs.train_args`를 파싱한 값과 같다 (`device`만 실행 환경에 따라 다르다)
- α ≠ 0이면 `style_sha256`이 저장소의 `style/norm.json`·`style/w_{기사}.json`과 `gpu_train/inputs.sha256`의
  특성 캐시 해시와 같고, `w_p`가 지문 파일의 w와 같다. α = 0이면 두 키가 없다
- 스타일 항 v2(κ가 있는 정의)는 `style_sha256`과 목표 `style_goal`이 저장소의 목표 파일과 같고, 모든 갱신의 이동량이
  기록됐으며, v의 길이가 상한을 넘지 않는다
- 새 분할(`data/split20`)을 쓰는 정의는 국면 수가 `style/split20.json`과 같다
- `DONE`이 있고, 마지막 train 기록의 갱신이 `total_steps`다
- train 기록의 손실 항과 기울기 노름이 모두 유한하다. α ≠ 0이거나 v2면 스타일 항이 0이 아닌 기록이 있고, 둘 다 아니면 모두 0이다

종료 코드: 0 통과, 1 불일치, 2 폴더나 파일이 없음

학습 정의의 인자 파서를 쓰려고 `src.train.train`(torch, numpy)을 불러온다. 서버에서는 학습용 conda 환경
(`site.env`의 `CONDA_ENV`)을 켜고 실행한다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

from gpu_train import runs

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "gpu_train" / "inputs.sha256"
# 실행 환경에 따라 정해지는 인자. 학습 결과에 영향이 없다
ENVIRONMENT_ARGS = {"device"}
FINITE_KEYS = ("loss", "imitation", "style", "strength", "grad_norm")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_hashes(path: Path = MANIFEST) -> dict[str, str]:
    """`inputs.sha256`의 경로 → SHA-256. 주석 줄은 건너뛴다."""
    hashes = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            digest, name = line.split(maxsplit=1)
            hashes[name.strip()] = digest
    return hashes


def expected_config(run_id: str) -> dict:
    """학습 정의가 만드는 `config.json`의 인자 부분 (JSON으로 저장한 뒤의 값)."""
    from src.train.train import build_parser, recorded_args  # torch를 불러오므로 필요할 때만

    command = runs.train_args(run_id)
    return json.loads(json.dumps(recorded_args(build_parser().parse_args(command[4:]))))


def expected_style(player: str, style_dir: Path, manifest: dict[str, str]) -> tuple[dict[str, str], list[float]]:
    w_path = style_dir / f"w_{player}.json"
    hashes = {
        "features": manifest.get(f"data/processed/{player}/features.npz", "(inputs.sha256에 없음)"),
        "norm": sha256(style_dir / "norm.json"),
        "w": sha256(w_path),
    }
    w = [float(value) for value in json.loads(w_path.read_text(encoding="utf-8"))["w"]]
    return hashes, w


def expected_target(player: str, kappa: float, style_dir: Path) -> tuple[dict[str, str], list[float]]:
    """스타일 항 v2의 (SHA-256, 목표 t = g + κ · d)."""
    path = style_dir / f"target20_{player}.json"
    content = json.loads(path.read_text(encoding="utf-8"))
    hashes = {"norm": sha256(style_dir / "norm.json"), "train_jsonl": content["sha256"]["train_jsonl"],
              **content["sha256"]["content"], "target": sha256(path)}
    return hashes, [g + kappa * d for g, d in zip(content["gap"], content["contrast"], strict=True)]


def check_target(config: dict, records: list[dict], player: str, kappa: float, style_dir: Path) -> list[str]:
    problems = []
    hashes, goal = expected_target(player, kappa, style_dir)
    if config.get("style_sha256") != hashes:
        problems.append(f"style_sha256: config.json {config.get('style_sha256')}, 저장소 {hashes}")
    if config.get("style_goal") != goal:
        problems.append(f"style_goal: config.json {config.get('style_goal')}, 목표 파일 {goal}")
    if not any(record.get("type") == "style_start" for record in records):
        problems.append("첫 갱신의 이동량(style_start) 기록이 없다")
    previous = 0
    for record in (r for r in records if r.get("type") == "train"):
        v, shift = record.get("style_v") or [None], record.get("style_shift") or [None]
        if not all(is_finite_number(value) for value in (*v, *shift)):
            problems.append(f"갱신 {record['step']}: style_v나 style_shift가 없거나 유한하지 않다")
        elif math.hypot(*v) > config.get("style_vmax", 0) * (1 + 1e-9):
            problems.append(f"갱신 {record['step']}: v의 길이 {math.hypot(*v)}가 상한 {config.get('style_vmax')}을 넘는다")
        if record.get("style_updates") != record["step"] - previous:
            problems.append(f"갱신 {record['step']}: 이동량을 모은 갱신 {record.get('style_updates')}개, "
                            f"기록 사이의 갱신 {record['step'] - previous}개")
        previous = record["step"]
    return problems


def effective_warmup(warmup_steps: int, total_steps: int) -> int:
    """`src/train/train.py`가 실제로 쓰고 `config.json`에 기록하는 워밍업: 전체 갱신의 10%를 넘지 않는다."""
    return min(warmup_steps, max(1, total_steps // 10))


def is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def read_log(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def check(run_id: str, folder: Path, style_dir: Path = REPO / "style", manifest: Path = MANIFEST,
          expected: dict | None = None) -> tuple[list[str], dict]:
    """(문제 목록, 요약). 문제 목록이 비어 있으면 통과다. `expected`는 테스트에서 설정을 바꿔 넣을 때 쓴다."""
    run = runs.get_run(run_id)
    for name in ("config.json", "log.jsonl"):
        if not (folder / name).exists():
            raise FileNotFoundError(f"{folder / name}가 없다")
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    records = read_log(folder / "log.jsonl")
    problems = []

    # 학습 설정
    expected = expected_config(run_id) if expected is None else expected
    total = config.get("total_steps")
    if "warmup_steps" in expected and isinstance(total, int):
        # 짧은 학습(smoke)은 워밍업이 줄어든 값으로 기록된다
        expected = expected | {"warmup_steps": effective_warmup(expected["warmup_steps"], total)}
    for key, value in expected.items():
        if key in ENVIRONMENT_ARGS:
            continue
        if key not in config:
            problems.append(f"config.json에 {key}가 없다")
        elif config[key] != value:
            problems.append(f"{key}: config.json {config[key]!r}, 정의 {value!r}")

    # 스타일 입력
    if run.alpha:
        hashes, w = expected_style(run.player, style_dir, manifest_hashes(manifest))
        recorded = config.get("style_sha256")
        if recorded is None:
            problems.append("α ≠ 0인데 config.json에 style_sha256이 없다")
        else:
            for key, digest in hashes.items():
                if recorded.get(key) != digest:
                    problems.append(f"style_sha256.{key}: config.json {recorded.get(key)}, 저장소 {digest}")
        if config.get("w_p") != w:
            problems.append(f"w_p: config.json {config.get('w_p')}, style/w_{run.player}.json {w}")
    elif run.kappa is not None:
        problems += check_target(config, records, run.player, run.kappa, style_dir)
        if "w_p" in config:
            problems.append("스타일 항 v2인데 config.json에 w_p 키가 있다")
    else:
        for key in ("style_sha256", "w_p"):
            if key in config:
                problems.append(f"α = 0인데 config.json에 {key} 키가 있다")

    if run.data_root == runs.SPLIT20:
        positions = json.loads((style_dir / "split20.json").read_text(encoding="utf-8"))["players"][run.player]["positions"]
        val = min(positions["dev"], expected.get("eval_positions") or positions["dev"])
        for key, value in (("train_positions", positions["train"]), ("val_positions", val)):
            if config.get(key) != value:
                problems.append(f"{key}: config.json {config.get(key)}, style/split20.json {value}")

    # 끝까지 돌았는가
    train = [record for record in records if record.get("type") == "train"]
    if not (folder / "DONE").exists():
        problems.append("DONE이 없다 (학습이 끝나지 않았다)")
    if not train:
        problems.append("log.jsonl에 train 기록이 없다")
    elif train[-1]["step"] != total:
        problems.append(f"마지막 train 기록의 갱신 {train[-1]['step']}, total_steps {total}")

    # 값이 유한한가, 스타일 항이 켜졌는가
    for record in train:
        bad = [key for key in FINITE_KEYS if not is_finite_number(record.get(key))]
        if bad:
            problems.append(f"갱신 {record['step']}: 유한하지 않거나 없는 값 {', '.join(bad)}")
    styles = [record.get("style", 0.0) for record in train]
    styled = run.alpha or run.kappa is not None
    if styled and train and not any(value != 0 for value in styles):
        problems.append("α ≠ 0인데 스타일 항이 모든 기록에서 0이다")
    if not styled and any(value != 0 for value in styles):
        problems.append("α = 0인데 스타일 항이 0이 아닌 기록이 있다")

    summary = {
        "run": run_id, "player": run.player, "alpha": run.alpha, "lam": run.lam,
        **({} if run.kappa is None else {"kappa": run.kappa}),
        "total_steps": total, "last_step": train[-1]["step"] if train else None,
        "elapsed_hours": round(train[-1]["elapsed"] / 3600, 2) if train and "elapsed" in train[-1] else None,
        "max_memory_gib": max((record.get("max_memory_gib", 0.0) for record in train), default=None),
        "resumes": sum(record.get("type") == "resume" for record in records),
        "first": {key: train[0].get(key) for key in FINITE_KEYS} if train else None,
        "last": {key: train[-1].get(key) for key in FINITE_KEYS} if train else None,
        "evals": sum(record.get("type") == "eval" for record in records),
    }
    return problems, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="회수한 학습 폴더를 학습 정의와 대조한다")
    parser.add_argument("run_id")
    parser.add_argument("--dir", type=Path, default=None, help="기본값: runs/gpu/{run_id}")
    ns = parser.parse_args(argv)
    try:
        folder = ns.dir or REPO / runs.out_dir(ns.run_id)
        problems, summary = check(ns.run_id, folder)
    except KeyError as error:
        print(f"오류: {error.args[0]}", file=sys.stderr)
        return 2
    except FileNotFoundError as error:
        print(f"오류: {error}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if problems:
        print(f"불일치 {len(problems)}건:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("통과")
    return 0


if __name__ == "__main__":
    sys.exit(main())
