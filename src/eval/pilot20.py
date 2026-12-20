"""스타일 항 v2 파일럿(P1~P6)을 읽는 규칙 ①~④ (Task #20, mydocs/tech/style_term_v2.md 4.2절, 세부는 5.4절).

    python -m src.eval.pilot20        → runs/eval/task20/pilot.json, pilot.md

① 학습 마지막 20% 갱신의 평균 이동량과 목표의 거리 ≤ 0.02, v가 상한에 닿은 비율 < 5%
② (κ = 1) dev에서 (새 항 − α = 0)·d̂의 구간 하한 > 0, 값이 필요한 이동 (t − α = 0의 이동량)·d̂의 절반 이상
③ dev top1 차이 (새 항 − α = 0)의 구간 하한 > −2%p
④ dev regret_top1의 구간 상한 < 0.02

본 학습 권고: κ = 1 두 모델이 ①~④를, κ = 0 두 모델이 ①을 만족할 때만. 그 밖의 값은 보고만 한다.
학습 폴더가 학습 정의와 다르거나 덤프가 그 어댑터의 것이 아니면 계산하지 않고 멈춘다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from gpu_train import check_run, runs
from src.eval import metrics, stats
from src.eval.judge import load_data
from src.players import PLAYERS
from src.style import a56, b6
from src.style.features import FEATURES

ROOT = Path(__file__).resolve().parents[2]
DUMP = ROOT / "runs" / "gpu" / "dump20"
OUT = ROOT / "runs" / "eval" / "task20"
PILOT = {"tal": {"control": "P1", 0.0: "P3", 1.0: "P5"}, "smyslov": {"control": "P2", 0.0: "P4", 1.0: "P6"}}
NAMES = tuple(PLAYERS)
TAIL = 0.2
DISTANCE, CAP, REACH, TOP1, REGRET = 0.02, 0.05, 0.5, -0.02, 0.02


def tail_shift(records: list[dict], total: int) -> dict:
    """마지막 20% 갱신의 평균 이동량(국면 평균)과 상한 비율. 구간 전체가 80% 지점 뒤에 있는 기록만 쓴다."""
    train = [r for r in records if r["type"] == "train"]
    starts = [0, *(r["step"] for r in train[:-1])]
    part = [r for r, start in zip(train, starts) if start >= total * (1 - TAIL)]
    n, updates = sum(r["style_positions"] for r in part), sum(r["style_updates"] for r in part)
    shift = sum(np.array(r["style_shift"]) * r["style_positions"] for r in part) / n
    return {"shift": shift.tolist(), "positions": n, "updates": updates,
            "capped": sum(r["style_capped"] for r in part) / updates,
            "v_size": float(np.mean([np.linalg.norm(r["style_v"]) for r in part])), "v": train[-1]["style_v"]}


def rule1(records: list[dict], total: int, goal: list[float]) -> dict:
    out = tail_shift(records, total)
    out["distance"] = float(np.linalg.norm(np.array(out["shift"]) - goal))
    return {**out, "goal": list(goal), "pass": out["distance"] <= DISTANCE and out["capped"] < CAP}


def study_rows(data: b6.StyleDump, player: int) -> np.ndarray:
    """그 기사 dev에서 목표를 잰 조건(ply ≥ 20, 합법수 2개 이상)의 국면."""
    return np.flatnonzero((data.player == player) & (data.ply >= 20) & (np.diff(data.offsets) >= 2))


def mean_interval(values: np.ndarray, data: b6.StyleDump, rows: np.ndarray, n_boot: int) -> dict:
    """국면 평균과 대국 단위 부트스트랩 구간."""
    group, n = stats.group_index(data.game[rows])
    weights = stats.resample_weights(n, n_boot, np.random.default_rng(stats.SEED))
    return stats.ratio_ci(stats.group_sums(values, group, n), stats.group_sums(np.ones(len(rows)), group, n), weights).as_dict()


def rule2(data: b6.StyleDump, player: int, model: str, control: str, goal: np.ndarray, contrast: np.ndarray,
          n_boot: int = stats.N_BOOT) -> dict:
    rows = study_rows(data, player)
    direction = contrast / np.linalg.norm(contrast)
    moved, before = data.expected(model)[rows], data.expected(control)[rows]
    iv = mean_interval((moved - before) @ direction, data, rows, n_boot)
    needed = float((goal - (before - data.expected("base")[rows]).mean(axis=0)) @ direction)
    return {**iv, "needed": needed, "share": iv["value"] / needed,
            "pass": iv["low"] > 0 and iv["value"] >= REACH * needed}


def describe(data: b6.StyleDump, player: int, model: str, control: str | None, goal: np.ndarray | None,
             n_boot: int) -> dict:
    """보고용: 성분별 이동량, 남은 격차, 분포 거리."""
    rows = study_rows(data, player)
    expected, base = data.expected(model)[rows], data.expected("base")[rows]
    gap = data.actual()[rows] - expected
    w1 = a56.distances(data, model, rows, np.ones((1, len(rows))))["w1"][0]
    out = {}
    for k, name in enumerate(FEATURES):
        out[name] = {"shift": float((expected - base)[:, k].mean()), "goal": None if goal is None else float(goal[k]),
                     "gap": mean_interval(gap[:, k], data, rows, n_boot), "w1": float(w1[k])}
        if control is not None:
            out[name]["from_control"] = mean_interval((expected - data.expected(control)[rows])[:, k], data, rows, n_boot)
    return out


def separation(data: b6.StyleDump, one: str, two: str) -> float:
    """같은 국면(세 기사 dev)에서 두 모델의 평균 특성 사이의 거리."""
    rows = np.concatenate([study_rows(data, p) for p in range(len(NAMES))])
    return float(np.linalg.norm((data.expected(one)[rows] - data.expected(two)[rows]).mean(axis=0)))


def judge(data: metrics.Data, style: b6.StyleDump, logs: dict[str, tuple[list[dict], int]], targets: dict[str, dict],
          pilot: dict = PILOT, n_boot: int = stats.N_BOOT) -> dict:
    """logs[모델] = (학습 기록, total_steps), targets[기사] = style/target20_{기사}.json."""
    out = {"models": {}, "separation": {}}
    for name, models in pilot.items():
        p, control = NAMES.index(name), models["control"]
        contrast = np.array(targets[name]["contrast"])
        out["models"][control] = {"player": name, "kappa": None, "imitation": metrics.c3_metrics(data, p, control, n_boot),
                                  "features": describe(style, p, control, None, None, n_boot)}
        for kappa in (0.0, 1.0):
            model = models[kappa]
            goal = np.array(targets[name]["gap"]) + kappa * contrast
            change = metrics.a_metrics(data, p, model, n_boot, reference=control)["A1"]["all"]
            strength = metrics.c3_metrics(data, p, model, n_boot)
            rules = {"1": rule1(*logs[model], goal.tolist())}
            if kappa:
                rules["2"] = rule2(style, p, model, control, goal, contrast, n_boot)
            rules["3"] = {**change["top1"], "pass": change["top1"]["low"] > TOP1}
            rules["4"] = {**strength["regret_top1"], "pass": strength["regret_top1"]["high"] < REGRET}
            out["models"][model] = {"player": name, "kappa": kappa, "rules": rules, "change": change,
                                    "imitation": strength, "features": describe(style, p, model, control, goal, n_boot)}
    tal, smyslov = pilot["tal"], pilot["smyslov"]
    for label, key in (("α = 0", "control"), ("κ = 0", 0.0), ("κ = 1", 1.0)):
        out["separation"][label] = separation(style, tal[key], smyslov[key])
    failed = [f"{models[1.0]} {rule}" for models in pilot.values()
              for rule, value in out["models"][models[1.0]]["rules"].items() if not value["pass"]]
    failed += [f"{models[0.0]} 1" for models in pilot.values() if not out["models"][models[0.0]]["rules"]["1"]["pass"]]
    out["failed"], out["recommend"] = failed, not failed
    return out


def report(result: dict) -> str:
    def cell(rule: str, value: dict) -> str:
        mark = "○" if value["pass"] else "×"
        if rule == "1":
            return f"{mark} 거리 {value['distance']:.4f}, 상한 {value['capped']:.1%}"
        text = f"{mark} {value['value']:+.4f} [{value['low']:+.4f}, {value['high']:+.4f}]"
        return text + (f", 필요한 이동 {value['needed']:+.4f}의 {value['share']:.0%}" if rule == "2" else "")

    lines = ["# 스타일 항 v2 파일럿: 규칙 ①~④", "", "| 모델 | 기사 | κ | ① | ② | ③ | ④ |", "|---|---|---|---|---|---|---|"]
    for model, info in result["models"].items():
        if "rules" in info:
            cells = [cell(rule, info["rules"][rule]) if rule in info["rules"] else "—" for rule in "1234"]
            lines.append(f"| {model} | {info['player']} | {info['kappa']:g} | " + " | ".join(cells) + " |")
    verdict = "권고한다" if result["recommend"] else f"권고하지 않는다 (만족하지 못한 것: {', '.join(result['failed'])})"
    lines += ["", f"**본 학습: {verdict}**", "", "## 성분별 (dev, ply 20 이상. 보고만)", "",
              "| 모델 | 성분 | 이동량 | 목표 | α = 0과의 차이 | 남은 격차 | Wasserstein |", "|---|---|---|---|---|---|---|"]
    for model, info in result["models"].items():
        for name, row in info["features"].items():
            interval = lambda iv: f"{iv['value']:+.4f} [{iv['low']:+.4f}, {iv['high']:+.4f}]"  # noqa: E731
            lines.append(f"| {model} | {name} | {row['shift']:+.4f} | " + ("—" if row["goal"] is None else f"{row['goal']:+.4f}")
                         + f" | {interval(row['from_control']) if 'from_control' in row else '—'} | {interval(row['gap'])} | {row['w1']:.4f} |")
    lines += ["", "탈 모델과 스미슬로프 모델 사이의 거리 (같은 국면): "
              + ", ".join(f"{label} {value:.4f}" for label, value in result["separation"].items()),
              "", "seed가 하나이고 1 epoch인 파일럿이다. 규칙을 만족해도 기풍 주입이 성공했다는 뜻이 아니다."]
    return "\n".join(lines) + "\n"


def load_runs(root: Path, dump: Path) -> dict[str, tuple[list[dict], int]]:
    """학습 폴더가 정의와 같고 덤프가 그 어댑터의 것인지 확인한 뒤 학습 기록을 읽는다."""
    logs = {}
    for model in (m for models in PILOT.values() for m in models.values()):
        folder = root / runs.out_dir(model)
        problems, summary = check_run.check(model, folder)
        if problems:
            raise ValueError(f"{model}이 학습 정의와 다르다: {problems}")
        recorded = json.loads((dump / f"{model}.json").read_text(encoding="utf-8"))["adapter_sha256"]
        if recorded != check_run.sha256(folder / "adapter.pt"):
            raise ValueError(f"{model}: 덤프가 {folder}의 adapter.pt로 만든 것이 아니다")
        logs[model] = (check_run.read_log(folder / "log.jsonl"), summary["total_steps"])
    return logs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dump", type=Path, default=DUMP)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    logs = load_runs(ROOT, args.dump)
    data, _, _ = load_data(args.dump, list(logs))
    style = b6.load(list(logs), args.dump, ROOT / runs.SPLIT20)  # 덤프가 dev의 것인지도 확인한다
    targets = {name: json.loads((ROOT / "style" / f"target20_{name}.json").read_text(encoding="utf-8")) for name in PILOT}
    result = judge(data, style, logs, targets)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "pilot.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    text = report(result)
    (args.out / "pilot.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
