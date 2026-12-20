"""스타일 항 v2의 η를 정하는 모의실험 (Task #20, mydocs/tech/style_term_v2.md 4.1절, 5.2절의 정정).

    python -m src.style.simulate --workers 14

모델 대신 베이스 정책을 기울인 π_u ∝ π_베이스 · exp(u · f̃)를 쓴다. u의 갱신은 모방 항과 스타일 항의 기울기를 분산으로 나눈
것에 (학습률 일정) / T를 곱한다. T는 반응 시간(갱신 수)이다. v는 학습에서 쓸 식 그대로 갱신한다.

조건 (5.2절, 기사·κ·T마다 seed 평균): κ = 1의 평균 거리 ≤ 0.02, κ = 0의 평균 거리가 스타일 항이 없을 때(η = 0)보다 0.005 넘게
크지 않음, rms 거리 ≤ 0.03, v가 상한에 닿은 비율 < 5%. T = 50, 200에서 모두 만족하는 가장 작은 η를 쓴다.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from src.style import fit, split
from src.style import target as style_target

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "runs" / "style" / "simulate20.json"
ETAS = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
TIMES = (50, 200, 800)
KAPPAS = (0.0, 1.0)
PLAYERS = ("tal", "smyslov")
REQUIRED_TIMES = (50, 200)  # 800은 보고만 한다
SEEDS = tuple(range(100, 110))  # 1차(0, 1, 2)와 겹치지 않는 새 seed
REPORT_SEEDS = SEEDS[:3]
VMAX = 2.53933
BATCH = 32
WARMUP = 200
EVAL_POSITIONS = 5000
EVALS = 20  # 마지막 20% 구간에서 모집단 이동량을 재는 횟수
TAIL = 0.2
MEAN_LIMIT, EXCESS_LIMIT, RMS_LIMIT, CAP_LIMIT = 0.02, 0.005, 0.03, 0.05


def update_v(v: np.ndarray, movement: np.ndarray, share: float, goal: np.ndarray, eta: float, vmax: float) -> np.ndarray:
    """v ← v + η · 비율 · (목표 − 이동량). 길이가 vmax를 넘으면 vmax로 줄인다."""
    v = v + eta * share * (goal - movement)
    size = np.linalg.norm(v)
    return v * (vmax / size) if size > vmax else v


def learning_rate(step: int, warmup: int, total: int) -> float:
    """src/train/train.py의 lr_factor와 같다 (torch를 부르지 않으려고 옮겨 적었고, 테스트로 대조한다)."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


class Pool20:
    """ply ≥ 20 국면을 채움(padding) 배열로 담은 자료."""

    def __init__(self, sample: fit.Sample, share: float, total_positions: int):
        counts = np.diff(sample.offsets)
        n, width = len(counts), counts.max()
        owner, column = np.repeat(np.arange(n), counts), np.arange(sample.offsets[-1]) - np.repeat(sample.offsets[:-1], counts)
        self.f = np.zeros((n, width, sample.x.shape[1] - 1), np.float32)
        self.logp = np.full((n, width), -np.inf, np.float32)
        self.f[owner, column], self.logp[owner, column] = sample.x[:, 1:], sample.x[:, 0]
        self.chosen = self.f[np.arange(n), sample.target].astype(np.float64)
        self.base = self.moments(np.arange(n), np.zeros(self.f.shape[2]))[0]
        self.share, self.total_positions = share, total_positions

    def moments(self, rows: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """국면별 (E_π[f̃] [n, F], 공분산의 국면 평균 [F, F])."""
        f, means, cov = None, [], np.zeros((self.f.shape[2],) * 2)
        for part in np.array_split(rows, max(1, len(rows) // 5000)):
            f = self.f[part].astype(np.float64)
            z = self.logp[part] + f @ u
            p = np.exp(z - z.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            weighted = p[..., None] * f
            mean = weighted.sum(axis=1)
            width = f.shape[2]
            cov += weighted.reshape(-1, width).T @ f.reshape(-1, width) - mean.T @ mean
            means.append(mean)
        return np.concatenate(means), cov / len(rows)


def simulate(data: Pool20, goal: np.ndarray, eta: float, time: float, seed: int, vmax: float = VMAX,
             steps: int | None = None, u0: np.ndarray | None = None) -> dict:
    rng = np.random.default_rng(seed)
    n, width = len(data.f), data.f.shape[2]
    steps = steps or math.ceil(data.total_positions / BATCH)
    warmup = min(WARMUP, max(1, steps // 10))
    sample = np.random.default_rng(12345).choice(n, min(n, EVAL_POSITIONS), replace=False)
    curvature = np.linalg.inv(data.moments(sample, np.zeros(width))[1])
    u, v = np.zeros(width) if u0 is None else np.array(u0, float), np.zeros(width)
    tail = int(steps * (1 - TAIL))
    when = set(np.linspace(tail, steps - 1, EVALS).astype(int).tolist())
    moved, capped, sizes = [], [], []
    for step in range(steps):
        rows = rng.integers(0, n, max(1, rng.binomial(BATCH, data.share)))
        mean, cov = data.moments(rows, u)
        movement, share = (mean - data.base[rows]).mean(axis=0), len(rows) / BATCH
        force = (data.chosen[rows] - mean).mean(axis=0) + cov @ v
        u = u + learning_rate(step, warmup, steps) / time * (curvature @ force)
        v = update_v(v, movement, share, goal, eta, vmax)
        if step >= tail:
            capped.append(np.linalg.norm(v) >= vmax * (1 - 1e-9))
            sizes.append(np.linalg.norm(v))
        if step in when:
            moved.append((data.moments(sample, u)[0] - data.base[sample]).mean(axis=0))
    moved = np.array(moved)
    return {"mean_distance": float(np.linalg.norm(moved.mean(axis=0) - goal)),
            "rms_distance": float(np.sqrt((np.linalg.norm(moved - goal, axis=1) ** 2).mean())),
            "capped": float(np.mean(capped)), "v_size": float(np.mean(sizes)), "v": v.tolist()}


def equilibrium(data: Pool20, goal: np.ndarray, gap: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """이동량이 목표와 같아지는 u와, 그때 모방 항과 균형을 이루는 v = C⁻¹(목표 − g)."""
    u, rows = np.zeros(len(goal)), np.arange(len(data.f))
    for _ in range(30):
        mean, cov = data.moments(rows, u)
        error = goal - (mean - data.base).mean(axis=0)
        if np.linalg.norm(error) < 1e-9:
            break
        u = u + np.linalg.solve(cov, error)
    return u, np.linalg.solve(cov, goal - gap)


def average(runs: list[dict]) -> dict[tuple, dict]:
    """(기사, κ, η, T) → seed 평균."""
    groups: dict[tuple, list[dict]] = {}
    for one in runs:
        groups.setdefault((one["player"], one["kappa"], one["eta"], one["time"]), []).append(one)
    return {key: {name: float(np.mean([one[name] for one in part]))
                  for name in ("mean_distance", "rms_distance", "capped", "v_size")} for key, part in groups.items()}


def passes(cells: dict[tuple, dict], player: str, kappa: float, eta: float, time: int) -> bool:
    cell = cells[player, kappa, eta, time]
    near = (cell["mean_distance"] - cells[player, kappa, 0.0, time]["mean_distance"] <= EXCESS_LIMIT if kappa == 0
            else cell["mean_distance"] <= MEAN_LIMIT)
    return near and cell["rms_distance"] <= RMS_LIMIT and cell["capped"] < CAP_LIMIT


def choose(cells: dict[tuple, dict]) -> float | None:
    for eta in ETAS:
        if all(passes(cells, p, k, eta, time) for p in PLAYERS for k in KAPPAS for time in REQUIRED_TIMES):
            return eta
    return None


DATA: dict[str, tuple[Pool20, dict]] = {}


def task(job: tuple) -> dict:
    player, kappa, eta, time, seed = job
    data, content = DATA[player]
    return {"player": player, "kappa": kappa, "eta": eta, "time": time, "seed": seed,
            **simulate(data, style_target.target(content, kappa), eta, time, seed)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    out = {"equilibrium": {}}
    for player in PLAYERS:
        content = json.loads(style_target.target_path(player).read_text(encoding="utf-8"))
        sample, _ = fit.read_train(player, data_dir=split.OUT / player)
        study = fit.study_sample(sample)
        DATA[player] = (Pool20(study, study.num_positions / sample.num_positions, sample.num_positions), content)
        for kappa in (*KAPPAS, 2.0, 3.0):
            u, v = equilibrium(DATA[player][0], style_target.target(content, kappa), np.array(content["gap"]))
            out["equilibrium"][f"{player} κ={kappa:g}"] = {"u": u.tolist(), "v": v.tolist(), "v_size": float(np.linalg.norm(v))}
            print(f"{player} κ={kappa:g}: 균형 v {np.round(v, 3).tolist()}, 크기 {np.linalg.norm(v):.3f}", flush=True)
    jobs = [(p, k, eta, time, seed) for p, k, eta, time in itertools.product(PLAYERS, KAPPAS, (0.0, *ETAS), TIMES)
            for seed in (SEEDS if time in REQUIRED_TIMES else REPORT_SEEDS)]
    with Pool(args.workers) as pool:
        out["runs"] = pool.map(task, jobs, chunksize=1)
    cells = average(out["runs"])
    out["eta"] = choose(cells)
    fit.write_json(OUT_PATH, out)
    print("seed 평균: 평균 거리 / rms 거리 / 상한 비율 / v의 크기")
    for player, kappa, eta in itertools.product(PLAYERS, KAPPAS, (0.0, *ETAS)):
        row = []
        for time in TIMES:
            mark = "" if eta == 0 else "○" if passes(cells, player, kappa, eta, time) else "×"
            row.append(f"T={time}: " + " / ".join(f"{value:.4f}" for value in cells[player, kappa, eta, time].values()) + f" {mark}")
        print(f"{player:<8} κ={kappa:g} η={eta:<6g}" + "   ".join(row))
    print("고른 η:", out["eta"])


if __name__ == "__main__":
    main()
