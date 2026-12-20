"""스타일 항 재설계의 진단 (Task #20 단계 1). 새 스타일 항이 줄일 격차가 있는지 잰다.

    python -m src.style.gap

격차 = 기사가 둔 수의 f̃ − 정책의 기대값 E_π[f̃(s,·)]의 국면 평균 (z-score 단위).

- train: 베이스와의 격차 g_p, 공통 성분을 뺀 g_p − ḡ, 쌍의 차이 g_p − g_q, 시대·색·오프닝별 쌍의 차이
- 기존 val 덤프: α = 0 어댑터(seed 2개)에 남은 격차. **계속할지를 정하는 데만** 쓴다
- 검정력: 기사의 평균을 정확히 재현하는 가상의 어댑터가 A5를 통과할 확률

구간은 대국 단위 부트스트랩 10,000회, seed 0, 백분위 95%다. 결정에 쓰는 구간은 12개 비교(성분 4 × 기사나 쌍 3)를
Bonferroni로 보정한다. 결정 규칙은 구현 계획서 task_m100_20_impl.md 단계 1에 측정 전에 고정했다. 결정에는 새 스타일 항을
적용할 구간인 ply ≥ 20을 쓴다.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.eval import stats
from src.players import PLAYERS
from src.style import b6, fit
from src.style.features import FEATURES

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "runs" / "style" / "gap20.json"
MIN_PLY = 20
COMPARISONS = len(FEATURES) * len(PLAYERS)  # 성분 4 × 기사(또는 쌍) 3
ADAPTERS = {"tal": ("R1", "R1s0"), "karpov": ("R8", "R8s0"), "smyslov": ("R2", "R2s0")}  # α = 0, seed 1과 0
PAIRS = (("tal", "karpov"), ("tal", "smyslov"), ("karpov", "smyslov"))


@dataclass
class Games:
    """대국별 합. sums[G, F]은 격차의 합, counts[G]은 국면 수."""

    sums: np.ndarray
    counts: np.ndarray

    @classmethod
    def of(cls, gap: np.ndarray, game: np.ndarray) -> "Games":
        index, n = stats.group_index(game)
        return cls(np.stack([stats.group_sums(gap[:, k], index, n) for k in range(gap.shape[1])], axis=1),
                   np.bincount(index, minlength=n).astype(np.float64))

    def mean(self) -> np.ndarray:
        return self.sums.sum(axis=0) / self.counts.sum()

    def boot(self, weights: np.ndarray) -> np.ndarray:
        """[반복, F]"""
        return (weights @ self.sums) / (weights @ self.counts)[:, None]


def policy_gap(x_features: np.ndarray, log_pi: np.ndarray, offsets: np.ndarray, target: np.ndarray) -> np.ndarray:
    """국면별 f̃(기사의 수) − E_π[f̃] [N, F]."""
    expected = np.add.reduceat(np.exp(log_pi.astype(np.float64))[:, None] * x_features, offsets[:-1], axis=0)
    return x_features[offsets[:-1] + target] - expected


def summarize(value: np.ndarray, boot: np.ndarray, names=FEATURES) -> dict:
    """성분별 값, 95% 구간, 12개 비교를 보정한 구간."""
    tail = 100 * 0.05 / COMPARISONS / 2
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    c_low, c_high = np.percentile(boot, [tail, 100 - tail], axis=0)
    return {name: {"value": float(value[k]), "interval": [float(low[k]), float(high[k])],
                   "corrected": [float(c_low[k]), float(c_high[k])]} for k, name in enumerate(names)}


def excludes_zero(interval: list[float]) -> bool:
    return interval[0] > 0 or interval[1] < 0


def remaining(results: dict[str, list[dict]]) -> dict:
    """규칙 "남은 격차 있음": 두 기사 이상에서, 어느 성분의 보정 구간이 두 seed 모두 0을 제외하고 부호가 같다."""
    found = {}
    for player, seeds in results.items():
        found[player] = [name for name in seeds[0]
                         if all(excludes_zero(one[name]["corrected"]) for one in seeds)
                         and len({one[name]["value"] > 0 for one in seeds}) == 1]
    return {"components": found, "holds": sum(bool(names) for names in found.values()) >= 2}


def distinct(pair: dict, early: np.ndarray, late: np.ndarray) -> dict:
    """규칙 "기사별 차이 뚜렷함": 보정 구간이 0을 제외하고, 부호가 연도 앞뒤 절반에서 유지되는 성분이 있다."""
    names = [name for k, name in enumerate(pair) if excludes_zero(pair[name]["corrected"])
             and np.sign(early[k]) == np.sign(late[k]) == np.sign(pair[name]["value"])]
    return {"components": names, "holds": bool(names)}


def decision(has_gap: bool, is_distinct: bool) -> str:
    if has_gap:
        return "남은 격차 있음 → 단계 2"
    return "남은 격차 없음, 기사별 차이 뚜렷함 → κ > 0 중심으로 단계 2" if is_distinct else "둘 다 아님 → 멈추고 특성 재검토를 묻는다"


def a5_power(gap: np.ndarray, game: np.ndarray, n_games: int, shift: float = 1.0, trials: int = 1000,
             n_boot: int = 1000, seed: int = stats.SEED) -> dict:
    """train을 모집단으로 보고 n_games 대국을 뽑아, 평균을 shift × 격차만큼 옮긴 가상 어댑터가 A5를 통과할 확률.

    모든 국면에서 기대값이 같은 양만큼 옮겨 간다고 본다. 어댑터 자신의 국면별 변동이 없으므로 실제보다 낙관적이다.
    """
    population = Games.of(gap, game)
    truth = population.mean() * shift
    rng = np.random.default_rng(seed)
    verdicts = {"통과": 0, "실패": 0, "판정 보류": 0}
    for _ in range(trials):
        pick = rng.integers(0, len(population.counts), n_games)
        sample = Games(population.sums[pick], population.counts[pick])
        delta = lambda mean: np.linalg.norm(mean - truth, axis=-1) - np.linalg.norm(mean, axis=-1)  # noqa: E731
        boot = delta(sample.boot(stats.resample_weights(n_games, n_boot, rng)))
        verdicts[stats.verdict(stats.interval(float(delta(sample.mean())), boot), "below")] += 1
    return {name: count / trials for name, count in verdicts.items()}


def read_meta(player: str) -> dict[str, np.ndarray]:
    with open(ROOT / "data" / "processed" / player / "train.jsonl", encoding="utf-8") as lines:
        rows = [(r["year"], r["eco"][:1] or "?", r["color"]) for r in map(json.loads, lines)]
    year, eco, color = zip(*rows)
    return {"year": np.array(year, dtype=float), "eco": np.array(eco), "color": np.array(color)}


def late_half(year: np.ndarray, game: np.ndarray) -> np.ndarray:
    """대국의 연도가 그 기사의 중앙값보다 크면 True (국면별)."""
    _, first = np.unique(game, return_index=True)
    return year > np.median(year[first])


def measure_train(n_boot: int) -> tuple[dict, dict]:
    """(결과, 기사별 국면 자료)."""
    data, out = {}, {}
    for player in PLAYERS:
        sample, _ = fit.read_train(player)
        gap = policy_gap(sample.x[:, 1:], sample.x[:, 0], sample.offsets, sample.target)
        data[player] = {"gap": gap, "game": sample.game, "ply": sample.ply, "legal": np.diff(sample.offsets),
                        **read_meta(player)}
    for label in ("all", "ply20"):
        keep = {p: (d["ply"] >= MIN_PLY) & (d["legal"] >= 2) if label == "ply20" else np.ones(len(d["ply"]), bool)
                for p, d in data.items()}
        games = {p: Games.of(d["gap"][keep[p]], d["game"][keep[p]]) for p, d in data.items()}
        streams = np.random.SeedSequence(stats.SEED).spawn(len(PLAYERS))
        boot = {p: g.boot(stats.resample_weights(len(g.counts), n_boot, np.random.default_rng(s)))
                for (p, g), s in zip(games.items(), streams)}
        point = {p: g.mean() for p, g in games.items()}
        common, common_boot = np.mean(list(point.values()), axis=0), np.mean(list(boot.values()), axis=0)
        out[label] = {
            "positions": {p: int(k.sum()) for p, k in keep.items()},
            "gap": {p: summarize(point[p], boot[p]) for p in data},
            "centered": {p: summarize(point[p] - common, boot[p] - common_boot) for p in data},
            "pairs": {f"{p}-{q}": summarize(point[p] - point[q], boot[p] - boot[q]) for p, q in PAIRS},
        }
    strata = {}
    masks = {p: (d["ply"] >= MIN_PLY) & (d["legal"] >= 2) for p, d in data.items()}
    for d in data.values():
        d["era"] = np.where(late_half(d["year"], d["game"]), "late", "early")
    for key in ("era", "color", "eco"):
        for value in sorted(set(np.concatenate([np.unique(d[key]) for d in data.values()]))):
            part = {p: masks[p] & (d[key] == value) for p, d in data.items()}
            if min(m.sum() for m in part.values()) < 1000:
                continue
            means = {p: data[p]["gap"][m].mean(axis=0) for p, m in part.items()}
            strata[f"{key}={value}"] = {
                "positions": {p: int(m.sum()) for p, m in part.items()},
                "pairs": {f"{p}-{q}": (means[p] - means[q]).tolist() for p, q in PAIRS}}
    out["strata"] = strata
    return out, data


def measure_val(n_boot: int) -> dict:
    """α = 0 어댑터와 베이스에 남은 격차 (자기 val)."""
    data = b6.load([run for pair in ADAPTERS.values() for run in pair])
    actual, out = data.actual(), {}
    for p, player in enumerate(PLAYERS):
        out[player] = {}
        for label, select in (("all", data.ply >= 0), ("ply20", data.ply >= MIN_PLY)):
            rows = (data.player == p) & select
            weights = None
            for run in ("base", *ADAPTERS[player]):
                games = Games.of((actual - data.expected(run))[rows], data.game[rows])
                if weights is None:  # 같은 대국이므로 세 모델이 같은 뽑기를 쓴다
                    weights = stats.resample_weights(len(games.counts), n_boot)
                out[player].setdefault(label, {})[run] = summarize(games.mean(), games.boot(weights))
            out[player][label]["games"] = len(games.counts)
    return out


def run(n_boot: int = stats.N_BOOT, trials: int = 1000) -> dict:
    train, data = measure_train(n_boot)
    val = measure_val(n_boot)
    has_gap = remaining({p: [val[p]["ply20"][r] for r in ADAPTERS[p]] for p in PLAYERS})
    pair = "tal-smyslov"
    is_distinct = distinct(train["ply20"]["pairs"][pair], np.array(train["strata"]["era=early"]["pairs"][pair]),
                           np.array(train["strata"]["era=late"]["pairs"][pair]))
    power = {}
    for p, d in data.items():
        for label in ("all", "ply20"):
            keep = (d["ply"] >= MIN_PLY) & (d["legal"] >= 2) if label == "ply20" else np.ones(len(d["ply"]), bool)
            power.setdefault(p, {})[label] = a5_power(d["gap"][keep], d["game"][keep], val[p][label]["games"],
                                                      trials=trials)
    return {"n_boot": n_boot, "seed": stats.SEED, "comparisons": COMPARISONS, "features": list(FEATURES),
            "train": train, "val_alpha0": val, "a5_power": power,
            "rules": {"remaining": has_gap, "distinct": is_distinct,
                      "decision": decision(has_gap["holds"], is_distinct["holds"])}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--n-boot", type=int, default=stats.N_BOOT)
    args = parser.parse_args()
    result = run(args.n_boot)
    fit.write_json(args.out, result)

    def show(title: str, table: dict) -> None:
        print(f"{title:<24}" + "  ".join(
            f"{v['value']:+.4f} [{v['corrected'][0]:+.4f}, {v['corrected'][1]:+.4f}]" for v in table.values()))

    print("성분:", ", ".join(FEATURES), "(구간은 12개 비교를 보정한 값)")
    for label in ("all", "ply20"):
        for kind in ("gap", "centered", "pairs"):
            for name, table in result["train"][label][kind].items():
                show(f"{label} {kind} {name}", table)
    for player, parts in result["val_alpha0"].items():
        for label, table in parts.items():
            for model in ("base", *ADAPTERS[player]):
                show(f"val {label} {player} {model}", table[model])
    for name, part in result["train"]["strata"].items():
        print(f"{name:<12} 탈-스미슬로프", np.round(part["pairs"]["tal-smyslov"], 4).tolist(), part["positions"])
    print("A5 통과 확률 (완벽한 재현):", json.dumps(result["a5_power"], ensure_ascii=False))
    print("결정:", json.dumps(result["rules"], ensure_ascii=False))


if __name__ == "__main__":
    main()
