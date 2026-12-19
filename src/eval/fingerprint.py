"""특성 있는 층의 B4·B8과 보조 B5·B9 (기준 문서 4.4~4.6절, Task #19).

    python -m src.eval.fingerprint --adapters R4,R10,R6 --b6 runs/eval/task19/star/b6.json --out runs/eval/task19/star/fingerprint.json

- B4: 모델의 1순위 수를 기사의 수 대신 써서 w_p와 같은 회귀로 ŵ_m을 추정한다 (S_val, ply ≥ 20, 합법수 2개 이상).
  G = d(탈, 스미슬로프) − max(d(탈, 카르포프), d(카르포프, 스미슬로프)). 실제 기사 지문이 예측 순서가 아니면
  (`style/w_compare.json`) 판정 보류다. 수렴하지 않은 반복은 빼고 그 수를 남긴다
- B5: ŵ_m과 w_q의 코사인 3×3. B9: B4와 B6의 기사 쌍 거리 순서 (둘 다 보고)
- B8: 탈·스미슬로프 어댑터의 1순위 수가 다른 국면에서 복잡도 c(정규화 전)의 차이

뽑기는 S_val 대국 단위, 기사별 층화 10,000회, seed 0이다 (4.4절 정정). 뽑기를 먼저 만들고 나눠 계산하므로
프로세스 수가 달라도 결과가 같다.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from src.eval import metrics, stats
from src.eval.metrics import segment_argmax
from src.players import PLAYERS
from src.style import fit
from src.style import norm as style_norm
from src.style.b6 import DUMP_DIR, STYLE_DIR, StyleDump, load, load_fingerprints
from src.style.features import FEATURES

NAMES = tuple(PLAYERS)
PAIRS = (("tal", "karpov"), ("tal", "smyslov"), ("karpov", "smyslov"))
COMPLEXITY = FEATURES.index("complexity")


def draws(data: StyleDump, n_boot: int = stats.N_BOOT) -> tuple[np.ndarray, np.ndarray]:
    """(국면별 대국 번호 [N], 기사별 층화 뽑기 [n_boot, G]). 대국 번호는 기사 순서로 이어진다."""
    group, _ = data.games()
    strata = [len(np.unique(data.game[data.player == p])) for p in np.unique(data.player)]
    return group, stats.stratified_weights(strata, n_boot)


def model_sample(data: StyleDump, model: str, group: np.ndarray) -> fit.Sample:
    """모델의 1순위 수를 '기사의 수'로 둔 회귀 표본 (w_p와 같은 국면 조건)."""
    x = np.column_stack([data.log_pi["base"].astype(np.float64), data.features])
    everything = fit.Sample(x, data.offsets, segment_argmax(data.log_pi[model], data.offsets), group, data.ply)
    return fit.study_sample(everything)


_sample: fit.Sample | None = None
_theta: np.ndarray | None = None


def _set_worker(sample: fit.Sample, theta: np.ndarray) -> None:
    global _sample, _theta
    _sample, _theta = sample, theta


def _refit(weights: np.ndarray) -> np.ndarray:
    """대국별 뽑힌 횟수 [B, G] → 반복별 ŵ [B, F]. 수렴하지 않으면 NaN."""
    out = np.full((len(weights), _sample.x.shape[1] - 1), np.nan)
    for r, times in enumerate(weights):
        weight = times[_sample.game]
        keep = weight > 0
        try:
            theta, _ = fit.fit(_sample.select(keep), weight[keep], theta0=_theta)
        except (RuntimeError, np.linalg.LinAlgError):
            continue
        out[r] = fit.direction(theta)
    return out


def model_fingerprint(sample: fit.Sample, weights: np.ndarray, workers: int = 1) -> tuple[np.ndarray | None, np.ndarray]:
    """(원표본 ŵ 또는 None, 반복별 ŵ [n_boot, F])."""
    empty = np.full((len(weights), sample.x.shape[1] - 1), np.nan)
    try:
        theta, _ = fit.fit(sample)
    except (RuntimeError, np.linalg.LinAlgError):
        return None, empty
    if workers <= 1:
        _set_worker(sample, theta)
        return fit.direction(theta), _refit(weights)
    chunks = np.array_split(weights, min(len(weights), workers * 4))
    with ProcessPoolExecutor(workers, initializer=_set_worker, initargs=(sample, theta)) as pool:
        return fit.direction(theta), np.concatenate(list(pool.map(_refit, chunks)))


def interval_of(value: float, boot: np.ndarray) -> dict:
    kept = boot[np.isfinite(boot)]
    if not len(kept):
        return {"value": float(value), "low": None, "high": None}
    return stats.interval(value, kept).as_dict()


def b4_b5(data: StyleDump, adapters: dict[str, str], w: np.ndarray, real_order_holds: bool,
          n_boot: int = stats.N_BOOT, workers: int = 1) -> dict:
    group, weights = draws(data, n_boot)
    point, boot, out = {}, {}, {"models": {}}
    for name in NAMES:
        sample = model_sample(data, adapters[name], group)
        point[name], boot[name] = model_fingerprint(sample, weights, workers)
        out["models"][name] = {
            "model": adapters[name], "positions": sample.num_positions,
            "w_hat": None if point[name] is None else point[name].tolist(),
            "not_converged": int(np.isnan(boot[name][:, 0]).sum())}
    if any(value is None for value in point.values()):
        return {**out, "B4": "판정 보류", "reason": "추정 불가 (원표본 회귀가 수렴하지 않음)"}
    g = stats.Interval(**interval_of(float(fit.order_gap(point)), fit.order_gap(boot)))
    out["pairs"] = {f"{a}-{b}": interval_of(float(1 - fit.cosine(point[a], point[b])), 1 - fit.cosine(boot[a], boot[b]))
                    for a, b in PAIRS}
    out["G"] = g.as_dict()
    out["G_by_interval"] = stats.verdict(g, "above") if g.low is not None else "판정 보류"
    out["real_order_holds"] = real_order_holds
    out["B4"] = out["G_by_interval"] if real_order_holds else "판정 보류"
    if not real_order_holds:
        out["reason"] = "실제 기사 지문의 순서가 제안서 예측과 다르다 (4.5절 데이터 전제)"
    out["B5"] = {name: {other: interval_of(float(fit.cosine(point[name], w[q])), fit.cosine(boot[name], w[q]))
                        for q, other in enumerate(NAMES)} for name in NAMES}
    return out


def b8(data: StyleDump, tal: str, smyslov: str, complexity: np.ndarray, n_boot: int = stats.N_BOOT) -> dict:
    """complexity[M]: 합법수별 c (정규화 전)."""
    group, weights = draws(data, n_boot)
    n_games = weights.shape[1]
    starts = data.offsets[:-1]
    one, two = (segment_argmax(data.log_pi[m], data.offsets) for m in (tal, smyslov))
    differ = one != two
    delta = complexity[starts + one] - complexity[starts + two]

    def mean(mask: np.ndarray) -> stats.Interval:
        mask = mask.astype(float)
        return stats.ratio_ci(stats.group_sums(delta * mask, group, n_games),
                              stats.group_sums(mask, group, n_games), weights)

    if not differ.any():
        return {"positions": 0, "B8": "판정 보류", "reason": "두 어댑터의 1순위 수가 모두 같다"}
    iv = mean(differ)
    p = np.exp(data.log_pi["base"].astype(np.float64))
    excess = complexity[starts + data.target] - np.add.reduceat(p * complexity, starts)
    actual = {}
    for q, name in enumerate(NAMES):
        own = data.player == q
        g, n = data.games(own)
        own_weights = stats.resample_weights(n, n_boot, np.random.default_rng(stats.SEED))
        actual[name] = stats.ratio_ci(stats.group_sums(excess[own], g, n),
                                      stats.group_sums(np.ones(int(own.sum())), g, n), own_weights).as_dict()
    late = differ & (data.ply >= 20)
    return {"models": [tal, smyslov], "delta_c": iv.as_dict(), "B8": stats.verdict(iv, "above"),
            "delta_c_ply20": mean(late).as_dict() if late.any() else None,
            "positions": int(differ.sum()), "share": float(differ.mean()),
            "ply": metrics.ply_distribution(data.ply[differ]), "ply_all": metrics.ply_distribution(data.ply),
            "actual_minus_base": actual}


def b9(b4: dict, confusion: list | None) -> dict:
    """기사 쌍을 거리가 큰 순서로. B6의 거리는 1 − (두 기사가 서로로 분류된 비율의 평균)이다 (탐색적)."""
    out = {}
    if "pairs" in b4:
        out["B4"] = sorted(b4["pairs"], key=lambda key: -b4["pairs"][key]["value"])
    if confusion is not None:
        m = np.asarray(confusion)
        index = {name: i for i, name in enumerate(NAMES)}
        mixed = {f"{a}-{b}": float(m[index[a], index[b]] + m[index[b], index[a]]) / 2 for a, b in PAIRS}
        out["B6"] = sorted(mixed, key=lambda key: mixed[key])
        out["B6_mixed"] = mixed
    return out


def raw_complexity(data: StyleDump, norm_path: Path = style_norm.NORM_PATH) -> np.ndarray:
    mu, sigma = style_norm.load(norm_path)
    return data.features[:, COMPLEXITY] * sigma[COMPLEXITY] + mu[COMPLEXITY]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dump", type=Path, default=DUMP_DIR)
    parser.add_argument("--adapters", required=True, help="탈,카르포프,스미슬로프 순")
    parser.add_argument("--b6", type=Path, default=None, help="src.style.b6 --judge 결과 (B9용)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=stats.N_BOOT)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    adapters = dict(zip(NAMES, args.adapters.split(","), strict=True))
    order = json.loads((STYLE_DIR / "w_compare.json").read_text(encoding="utf-8"))["order"]
    data = load(list(adapters.values()), args.dump)
    b4 = b4_b5(data, adapters, load_fingerprints(), bool(order["predicted_order_holds"]), args.n_boot, args.workers)
    confusion = json.loads(args.b6.read_text(encoding="utf-8"))["confusion"] if args.b6 else None
    result = {"adapters": adapters, "n_boot": args.n_boot, "B4": b4, "B9": b9(b4, confusion),
              "B8": b8(data, adapters["tal"], adapters["smyslov"], raw_complexity(data), args.n_boot)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
