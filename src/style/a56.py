"""A5·A6 정의 확인 (기준 문서 3.3절, 구현 계획서 단계 6). α = 0 어댑터에서 f̃로 계산한다.

    python -m src.style.a56
    python -m src.style.a56 --adapters R4,R10,R6 --out runs/eval/task19/star/a56.json

기사 p의 val 국면에서 어댑터(기본은 그 기사의 α = 0 어댑터)와 베이스를 비교한다.

    A5  μ_m = 국면 평균 E_{π_m}[f̃(s,·)], μ_p = 국면 평균 f̃(s, a_p). ΔA5 = ‖μ_어댑터 − μ_p‖ − ‖μ_베이스 − μ_p‖
    A6  성분 k별 1차원 Wasserstein 거리 W_k(m) = W1({f̃_k(s, â_m)}, {f̃_k(s, a_p)}). ΔA6 = Σ_k W_k(어댑터) − Σ_k W_k(베이스)

구간은 그 기사 val의 대국 단위 부트스트랩이다 (2.2절: 10,000회, seed 0, 백분위 95%). 반복마다 대국을 복원 추출하고,
뽑힌 횟수를 그 대국 국면의 가중치로 쓴다. 전체와 ply ≥ 20을 함께 낸다 (2.4절).
통과: 구간 상한 < 0, 실패: 구간 하한 > 0. α = 0 어댑터의 값은 기준선 기록이다.
w_p 방향 투영 w_p · μ도 보고한다 (3.3절 정의 보충). 판정에는 쓰지 않는다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.eval import stats
from src.players import PLAYERS
from src.style.b6 import ADAPTERS, DUMP_DIR, STYLE_DIR, StyleDump, load, load_fingerprints
from src.style.features import FEATURES

OUT_PATH = STYLE_DIR / "a56_alpha0.json"
MIN_PLY = 20
CHUNK = 500  # 부트스트랩 반복을 이만큼씩 나눠 계산한다 (메모리)


def wasserstein(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """같은 가중치를 갖는 두 표본 x[n], y[n]의 1차원 W1. weights[B, n] → [B].

    W1 = ∫ |F_x(t) − F_y(t)| dt. 두 표본을 합쳐 정렬하고, x에는 +가중치, y에는 −가중치를 둔 누적합이
    (F_x − F_y) × 가중치 합이다.
    """
    values = np.concatenate([x, y]).astype(np.float64)
    order = np.argsort(values, kind="stable")
    gaps = np.diff(values[order])
    signed = np.concatenate([weights, -weights], axis=1)[:, order]
    cumulative = np.cumsum(signed, axis=1)[:, :-1]
    return np.abs(cumulative) @ gaps / weights.sum(axis=1)


def distances(data: StyleDump, model: str, rows: np.ndarray, weights: np.ndarray) -> dict[str, np.ndarray]:
    """국면 rows에서 모델의 A5 거리 ‖μ_m − μ_p‖ [B]와 성분별 W1 [B, F]. weights[B, len(rows)]."""
    total = weights.sum(axis=1, keepdims=True)
    mu_m = weights @ data.expected(model)[rows] / total
    mu_p = weights @ data.actual()[rows] / total
    chosen, actual = data.chosen(model)[rows], data.actual()[rows]
    w1 = np.stack([wasserstein(chosen[:, k], actual[:, k], weights) for k in range(chosen.shape[1])], axis=1)
    return {"a5": np.linalg.norm(mu_m - mu_p, axis=1), "w1": w1}


def compare(data: StyleDump, player: int, adapter: str, select: np.ndarray, n_boot: int = stats.N_BOOT,
            seed: int = stats.SEED) -> dict:
    """기사 player의 val 중 select 국면에서 어댑터와 베이스의 ΔA5·ΔA6 (원표본 값과 구간)."""
    rows = np.flatnonzero((data.player == player) & select)
    group, n_groups = data.games(rows_mask(len(data.player), rows))
    draws = stats.resample_weights(n_groups, n_boot, np.random.default_rng(seed))
    point = {model: distances(data, model, rows, np.ones((1, len(rows)))) for model in ("base", adapter)}
    boot = {"a5": [], "a6": [], "w1": []}
    for start in range(0, n_boot, CHUNK):
        weights = draws[start:start + CHUNK][:, group]
        base, other = distances(data, "base", rows, weights), distances(data, adapter, rows, weights)
        boot["a5"].append(other["a5"] - base["a5"])
        boot["a6"].append(other["w1"].sum(axis=1) - base["w1"].sum(axis=1))
        boot["w1"].append(other["w1"] - base["w1"])
    boot = {key: np.concatenate(value) for key, value in boot.items()}

    a5 = stats.interval(float(point[adapter]["a5"][0] - point["base"]["a5"][0]), boot["a5"])
    a6 = stats.interval(float(point[adapter]["w1"][0].sum() - point["base"]["w1"][0].sum()), boot["a6"])
    per_component = {}
    for k, name in enumerate(FEATURES):
        low, high = np.percentile(boot["w1"][:, k], [2.5, 97.5])
        per_component[name] = {"base": float(point["base"]["w1"][0, k]), "adapter": float(point[adapter]["w1"][0, k]),
                               "diff": float(point[adapter]["w1"][0, k] - point["base"]["w1"][0, k]),
                               "interval": [float(low), float(high)]}
    return {
        "positions": len(rows), "games": n_groups,
        "a5": {"base": float(point["base"]["a5"][0]), "adapter": float(point[adapter]["a5"][0]),
               **a5.as_dict(), "verdict": stats.verdict(a5, "below")},
        "a6": {"base": float(point["base"]["w1"][0].sum()), "adapter": float(point[adapter]["w1"][0].sum()),
               **a6.as_dict(), "verdict": stats.verdict(a6, "below"), "components": per_component},
    }


def rows_mask(size: int, rows: np.ndarray) -> np.ndarray:
    mask = np.zeros(size, bool)
    mask[rows] = True
    return mask


def scale_check(data: StyleDump) -> dict:
    """척도 가정 확인: S_val 기사 실제 수의 성분별 f̃ 평균·표준편차 (train으로 정규화했으므로 0, 1에 가까워야 한다)."""
    actual, every = data.actual(), data.features
    return {"actual_moves": {name: {"mean": float(actual[:, k].mean()), "std": float(actual[:, k].std())}
                             for k, name in enumerate(FEATURES)},
            "legal_moves": {name: {"mean": float(every[:, k].mean()), "std": float(every[:, k].std())}
                            for k, name in enumerate(FEATURES)}}


def projection(data: StyleDump, player: int, adapter: str, w: np.ndarray) -> dict:
    """자기 val 국면 평균 f̃의 w_p 방향 투영: 베이스, 어댑터(π 기대값), 기사의 실제 수."""
    own = data.player == player
    return {name: float(value[own].mean(axis=0) @ w[player])
            for name, value in (("base", data.expected("base")), ("adapter", data.expected(adapter)),
                                ("actual", data.actual()))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dump", type=Path, default=DUMP_DIR)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--n-boot", type=int, default=stats.N_BOOT)
    parser.add_argument("--adapters", default=None, help="탈,카르포프,스미슬로프 순 (기본: α = 0 어댑터)")
    args = parser.parse_args()
    adapters = dict(zip(PLAYERS, args.adapters.split(","), strict=True)) if args.adapters else ADAPTERS
    if adapters != ADAPTERS and args.out == OUT_PATH:
        parser.error("α = 0이 아닌 어댑터는 --out을 따로 준다 (style/a56_alpha0.json을 덮어쓰지 않는다)")

    data = load(list(adapters.values()), args.dump)
    w = load_fingerprints()
    result = {"n_boot": args.n_boot, "seed": stats.SEED, "adapters": adapters, "scale": scale_check(data),
              "players": {}}
    for p, name in enumerate(PLAYERS):
        adapter = adapters[name]
        result["players"][name] = {
            "all": compare(data, p, adapter, np.ones(len(data.player), bool), args.n_boot),
            "ply20": compare(data, p, adapter, data.ply >= MIN_PLY, args.n_boot),
        }
        result.setdefault("projection", {})[name] = projection(data, p, adapter, w)
        for part, value in result["players"][name].items():
            print(f"{name} {adapter} {part}: 국면 {value['positions']}, 대국 {value['games']}, "
                  f"ΔA5 {value['a5']['value']:.4f} [{value['a5']['low']:.4f}, {value['a5']['high']:.4f}] "
                  f"{value['a5']['verdict']}, ΔA6 {value['a6']['value']:.4f} "
                  f"[{value['a6']['low']:.4f}, {value['a6']['high']:.4f}] {value['a6']['verdict']}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
