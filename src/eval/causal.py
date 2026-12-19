"""주장 D 인과: D1·D2·D3·D6·D8 (기준 문서 6절, Task #19).

    python -m src.eval.causal --quality runs/gpu/quality --match runs/gpu/match --out runs/eval/task19/causal.json

- S_p(m): S_val 평균 w_p · (f̃(s, â_m) − E_{π_베이스}[f̃]). K(m): C4의 평균 승률 손실
- D2 α 용량 반응, D1 기력 항 ablation (탈), D3 같은 S에서의 K 비교 (탈), D6 이동 방향, D8 seed 차이 대비 효과
- 뽑기는 S_val 대국 단위, 기사별 층화 10,000회, seed 0. 모든 값을 같은 뽑기로 계산하므로 쌍대다
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.eval import games, metrics, stats
from src.eval.fingerprint import draws
from src.players import PLAYERS
from src.style.b6 import DUMP_DIR, StyleDump, load, load_fingerprints, scores

NAMES = tuple(PLAYERS)
CURVE = {"tal": ("R1", "R3", "R4"), "karpov": ("R8", "R9", "R10"), "smyslov": ("R2", "R5", "R6")}  # α = 0, a₁, a₂
SEED0 = {"tal": "R1s0", "karpov": "R8s0", "smyslov": "R2s0"}
ABLATION = "R7"  # 탈, a₂, λ = 0
DIRECTIONS = 10_000


def all_models() -> list[str]:
    return [m for name in NAMES for m in CURVE[name]] + [ABLATION] + [SEED0[name] for name in NAMES]


def combine(verdicts) -> str:
    """모두 통과면 통과, 하나라도 실패면 실패, 그 밖은 판정 보류."""
    verdicts = list(verdicts)
    return "실패" if "실패" in verdicts else "통과" if all(v == "통과" for v in verdicts) else "판정 보류"


def wide_interval(value: float, boot: np.ndarray) -> stats.Interval:
    """계산할 수 없는 반복(NaN)을 하한에서는 −∞, 상한에서는 +∞로 둔 백분위 95% 구간 (6.4절 D3 정정)."""
    def percentile(values: np.ndarray, q: float) -> float:
        values = np.sort(values)
        position = (len(values) - 1) * q / 100
        low, high = values[int(np.floor(position))], values[int(np.ceil(position))]
        if not np.isfinite(low) or not np.isfinite(high):
            return float(low if not np.isfinite(low) else high)
        return float(low + (high - low) * (position - np.floor(position)))

    bad = np.isnan(boot)
    return stats.Interval(float(value), percentile(np.where(bad, -np.inf, boot), 2.5),
                          percentile(np.where(bad, np.inf, boot), 97.5))


def interpolate(s: np.ndarray, k: np.ndarray, s_at: np.ndarray) -> np.ndarray:
    """곡선 s[..., 3], k[..., 3]을 s_at에서 선형 보간한다. 단조 증가가 아니거나 범위 밖이면 NaN."""
    s, k, s_at = np.atleast_2d(s), np.atleast_2d(k), np.atleast_1d(s_at)
    usable = (s[:, 0] < s[:, 1]) & (s[:, 1] < s[:, 2]) & (s[:, 0] <= s_at) & (s_at <= s[:, 2])
    left = np.where(s_at <= s[:, 1], 0, 1)
    rows = np.arange(len(s))
    s0, s1, k0, k1 = s[rows, left], s[rows, left + 1], k[rows, left], k[rows, left + 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        value = k0 + (k1 - k0) * (s_at - s0) / (s1 - s0)
    return np.where(usable, value, np.nan)


def random_cosines(w: np.ndarray, count: int = DIRECTIONS, seed: int = stats.SEED) -> np.ndarray:
    """cos(u, w), u는 무작위 단위 벡터 (6.4절 D6 정정)."""
    u = np.random.default_rng(seed).standard_normal((count, len(w)))
    return u @ w / (np.linalg.norm(u, axis=1) * np.linalg.norm(w))


def causal(data: StyleDump, w: np.ndarray, loss: dict[str, np.ndarray], n_boot: int = stats.N_BOOT) -> dict:
    """loss[모델][N]: 국면별 C4 손실. data는 all_models()의 덤프를 갖는다."""
    group, weights = draws(data, n_boot)
    n_games = weights.shape[1]
    den = stats.group_sums(np.ones(len(group)), group, n_games)

    def mean(values: np.ndarray) -> tuple[float, np.ndarray]:
        return stats.boot_ratio(stats.group_sums(values, group, n_games), den, weights)

    s, k = {}, {}
    for p, name in enumerate(NAMES):
        for model in (*CURVE[name], SEED0[name], *((ABLATION,) if name == "tal" else ())):
            s[model] = mean(scores(data, model, w)[:, p])
            k[model] = mean(loss[model])

    def diff(table: dict, one: str, two: str) -> tuple[float, np.ndarray]:
        return table[one][0] - table[two][0], table[one][1] - table[two][1]

    out = {"n_boot": n_boot, "curve": {}, "D2": {}, "D6": {}}
    effects = {}
    for name in NAMES:
        zero, a1, a2 = CURVE[name]
        out["curve"][name] = {m: {"S": stats.interval(*s[m]).as_dict(), "K": stats.interval(*k[m]).as_dict()}
                              for m in (*CURVE[name], SEED0[name], *((ABLATION,) if name == "tal" else ()))}
        steps = {"a1-0": diff(s, a1, zero), "a2-a1": diff(s, a2, a1)}
        effects.update({f"D2 {name} {key}": value for key, value in steps.items()})
        total = stats.interval(*diff(s, a2, zero))
        ivs = {key: stats.interval(*value) for key, value in steps.items()}
        verdict = "실패" if total.high < 0 else "통과" if all(iv.low > 0 for iv in ivs.values()) else "판정 보류"
        out["D2"][name] = {**{key: iv.as_dict() for key, iv in ivs.items()}, "a2-0": total.as_dict(), "verdict": verdict}

    # D1: λ = 0에서 손실이 큰가
    tal = CURVE["tal"]
    effects["D1 tal"] = diff(k, ABLATION, tal[2])
    d1 = stats.interval(*effects["D1 tal"])
    out["D1"] = {"models": [ABLATION, tal[2]], "K_diff": d1.as_dict(), "verdict": stats.verdict(d1, "above")}

    # D3: S(R7)에서 λ = 1 곡선의 K와 비교
    s_curve = np.stack([s[m][1] for m in tal], axis=1)
    k_curve = np.stack([k[m][1] for m in tal], axis=1)
    k_hat = float(interpolate([s[m][0] for m in tal], [k[m][0] for m in tal], s[ABLATION][0])[0])
    if np.isnan(k_hat):
        out["D3"] = {"verdict": "판정 보류", "reason": "S(R7)가 λ = 1 곡선의 범위 밖이거나 곡선이 단조 증가가 아니다"}
    else:
        boot = k[ABLATION][1] - interpolate(s_curve, k_curve, s[ABLATION][1])
        iv = wide_interval(k[ABLATION][0] - k_hat, boot)
        out["D3"] = {"K_hat": k_hat, "diff": iv.as_dict(), "not_interpolable": int(np.isnan(boot).sum()),
                     "verdict": stats.verdict(iv, "above")}

    # D6: 특성 평균 이동의 방향
    def mean_vector(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sums = np.stack([stats.group_sums(values[:, j], group, n_games) for j in range(values.shape[1])], axis=1)
        return sums.sum(axis=0) / den.sum(), (weights @ sums) / (weights @ den)[:, None]

    def cosine(values: np.ndarray, target: np.ndarray) -> stats.Interval:
        point, boot = mean_vector(values)
        with np.errstate(invalid="ignore", divide="ignore"):
            cos = lambda v: v @ target / (np.linalg.norm(v, axis=-1) * np.linalg.norm(target))  # noqa: E731
            return wide_interval(cos(point), cos(boot))

    for p, name in enumerate(NAMES):
        zero, _, a2 = CURVE[name]
        reference = random_cosines(w[p])
        p95, median = (float(x) for x in np.percentile(reference, [95, 50]))
        move = data.expected(a2) - data.expected(zero)
        iv = cosine(move, w[p])
        verdict = "통과" if iv.low > p95 else "실패" if iv.high < median else "판정 보류"
        out["D6"][name] = {"cos": iv.as_dict(), "random_p95": p95, "random_median": median,
                           "delta": mean_vector(move)[0].tolist(), "verdict": verdict,
                           "alpha0_cos": cosine(data.expected(zero) - data.expected("base"), w[p]).as_dict()}

    # D8: 효과 − seed 차이의 최댓값
    noise = {}
    for label, table in (("S", s), ("K", k)):
        values = [diff(table, SEED0[name], CURVE[name][0]) for name in NAMES]
        noise[label] = (max(abs(v) for v, _ in values), np.max([np.abs(b) for _, b in values], axis=0))
        out.setdefault("seed_diff", {})[label] = {name: abs(v) for name, (v, _) in zip(NAMES, values)}
    margins = {}
    for key, (value, boot) in effects.items():
        n_value, n_boot_values = noise["K" if key.startswith("D1") else "S"]
        iv = stats.interval(value - n_value, boot - n_boot_values)
        margins[key] = {"effect": value, "seed_max": n_value, **iv.as_dict(), "verdict": stats.verdict(iv, "above")}
    out["D8"] = {"margins": margins, "verdict": combine(m["verdict"] for m in margins.values())}

    out["verdict"] = {"D1": out["D1"]["verdict"], "D2": combine(v["verdict"] for v in out["D2"].values()),
                      "D3": out["D3"]["verdict"], "D6": combine(v["verdict"] for v in out["D6"].values()),
                      "D8": out["D8"]["verdict"]}
    out["D"] = combine(out["verdict"].values())
    return out


def band_violation(dump: Path, models: list[str]) -> dict[str, float]:
    """D1 보고용: 탈 val의 band_violation."""
    with np.load(Path(dump) / "positions.npz") as positions:
        own = positions["player"] == 0
        offsets, target, regret = positions["offsets"], positions["target"], positions["regret"]
    out = {}
    for model in models:
        with np.load(Path(dump) / f"{model}.npz") as data:
            values = metrics.per_position(data["log_pi"], offsets, target, regret, metrics.TAU)
        out[model] = float(values["band_violation"][own].mean())
    return out


# ── 그림 ──────────────────────────────────────────────

COLORS = {"tal": "#257de0", "karpov": "#f47230", "smyslov": "#00b894"}
SHAPES = {"tal": "circle", "karpov": "square", "smyslov": "triangle"}
LABELS = {"tal": "탈", "karpov": "카르포프", "smyslov": "스미슬로프"}
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"


def ticks(low: float, high: float, count: int = 5) -> list[float]:
    raw = (high - low) / count
    scale = 10.0 ** np.floor(np.log10(raw))
    step = next(m * scale for m in (1, 2, 5, 10) if m * scale >= raw)
    return [float(step * i) for i in range(int(np.ceil(low / step - 1e-9)), int(np.floor(high / step + 1e-9)) + 1)]


def marker(shape: str, x: float, y: float, color: str) -> str:
    style = f'fill="{color}" stroke="{SURFACE}" stroke-width="2"'
    if shape == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" {style}/>'
    if shape == "square":
        return f'<rect x="{x - 5.5:.1f}" y="{y - 5.5:.1f}" width="11" height="11" {style}/>'
    return f'<path d="M{x:.1f} {y - 7:.1f} L{x + 7:.1f} {y + 5.5:.1f} L{x - 7:.1f} {y + 5.5:.1f} Z" {style}/>'


def panel(left: float, title: str, unit: str, series: dict, extra: tuple | None, limit: float | None) -> list[str]:
    """한 칸: series[기사] = [(x, y)] × 3 (α = 0, a₁, a₂)."""
    top, width, height = 100, 380, 300
    points = [p for line in series.values() for p in line] + ([extra] if extra else [])
    xs, ys = [p[0] for p in points], [p[1] for p in points] + ([limit] if limit is not None else [])
    pad = lambda v: ((max(v) - min(v)) or abs(max(v)) or 1.0) * 0.1  # noqa: E731
    x0, x1, y0, y1 = min(xs) - pad(xs), max(xs) + pad(xs), min(ys) - pad(ys), max(ys) + pad(ys)
    px = lambda x: left + (x - x0) / (x1 - x0) * width  # noqa: E731
    py = lambda y: top + height - (y - y0) / (y1 - y0) * height  # noqa: E731
    out = [f'<text x="{left}" y="{top - 32}" font-size="15" font-weight="600" fill="{INK}">{title}</text>',
           f'<text x="{left}" y="{top - 14}" font-size="12" fill="{MUTED}">{unit}</text>']
    for t in ticks(y0, y1):
        out.append(f'<line x1="{left}" x2="{left + width}" y1="{py(t):.1f}" y2="{py(t):.1f}" stroke="{GRID}"/>'
                   f'<text x="{left - 8}" y="{py(t) + 4:.1f}" font-size="11" text-anchor="end" fill="{MUTED}">{t:.4g}</text>')
    for t in ticks(x0, x1):
        out.append(f'<text x="{px(t):.1f}" y="{top + height + 18}" font-size="11" text-anchor="middle" fill="{MUTED}">{t:.4g}</text>')
    out.append(f'<text x="{left + width / 2}" y="{top + height + 38}" font-size="12" text-anchor="middle" fill="{MUTED}">'
               '스타일 발현 S (자기 지문 점수)</text>')
    if limit is not None:
        out.append(f'<line x1="{left}" x2="{left + width}" y1="{py(limit):.1f}" y2="{py(limit):.1f}" stroke="{MUTED}" '
                   f'stroke-dasharray="5 4"/><text x="{left + 4}" y="{py(limit) - 5:.1f}" font-size="11" '
                   f'fill="{MUTED}">한계 {limit:.4g}</text>')
    for name, line in series.items():
        path = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in line)
        out.append(f'<polyline points="{path}" fill="none" stroke="{COLORS[name]}" stroke-width="2"/>')
    for name, line in series.items():
        out += [marker(SHAPES[name], px(x), py(y), COLORS[name]) for x, y in line]
        out.append(f'<text x="{px(line[-1][0]):.1f}" y="{py(line[-1][1]) - 12:.1f}" font-size="12" text-anchor="middle" '
                   f'fill="{INK}" stroke="{SURFACE}" stroke-width="4" paint-order="stroke">{LABELS[name]} a₂</text>')
    if extra:
        x, y = px(extra[0]), py(extra[1])
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{SURFACE}" stroke="{COLORS["tal"]}" stroke-width="2"/>')
    return out


def svg(curve: dict, elo: dict[str, float] | None, base_loss: float) -> str:
    """D2 트레이드오프 곡선. 왼쪽 K, 오른쪽 C1 Elo (있을 때)."""
    s = lambda name, m: curve[name][m]["S"]["value"]  # noqa: E731
    loss = {n: [(s(n, m), curve[n][m]["K"]["value"]) for m in CURVE[n]] for n in NAMES}
    body = panel(80, "평균 승률 손실 K", "Stockfish 기준, 낮을수록 강함. 점선은 베이스 + 0.02 (C4 한계)", loss,
                 (s("tal", ABLATION), curve["tal"][ABLATION]["K"]["value"]), base_loss + games.LOSS_LIMIT)
    width = 500
    if elo:
        points = {n: [(s(n, m), elo[m]) for m in CURVE[n]] for n in NAMES}
        body += panel(560, "베이스 대비 Elo (C1)", "높을수록 강함. 점선은 비열등 한계", points,
                      (s("tal", ABLATION), elo[ABLATION]), games.ELO_LIMIT)
        width = 980
    legend, x = [], 80
    for name in NAMES:
        legend.append(marker(SHAPES[name], x + 6, 34, COLORS[name]) +
                      f'<text x="{x + 18}" y="38" font-size="12" fill="{INK}">{LABELS[name]}</text>')
        x += 40 + 13 * len(LABELS[name])
    legend.append(f'<circle cx="{x + 6}" cy="34" r="6" fill="{SURFACE}" stroke="{COLORS["tal"]}" stroke-width="2"/>'
                  f'<text x="{x + 18}" y="38" font-size="12" fill="{INK}">탈 λ = 0</text>')
    note = f'<text x="80" y="462" font-size="11" fill="{MUTED}">선의 점은 α = 0, a₁, a₂ 순서로 이어진다.</text>'
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="480" viewBox="0 0 {width} 480" '
            f'font-family="system-ui, \'Malgun Gothic\', sans-serif"><rect width="{width}" height="480" fill="{SURFACE}"/>'
            + "".join(legend + body) + note + "</svg>\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dump", type=Path, default=DUMP_DIR)
    parser.add_argument("--quality", type=Path, required=True)
    parser.add_argument("--match", type=Path, default=None, help="C1_{모델} 폴더들 (Elo 보고와 그림)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=stats.N_BOOT)
    args = parser.parse_args(argv)
    models = all_models()
    loss = {}
    for model in ["base", *models]:
        with np.load(args.quality / f"{model}.npz") as data:
            loss[model] = data["loss"]
    result = causal(load(models, args.dump), load_fingerprints(), loss, args.n_boot)
    result["base_K"] = float(loss["base"].mean())
    result["D1"]["band_violation"] = band_violation(args.dump, [ABLATION, CURVE["tal"][2]])
    elo = None
    if args.match:
        result["C1"] = {m: games.c1(games.read_dir(args.match / f"C1_{m}")[1], args.n_boot)
                        for m in [m for name in NAMES for m in CURVE[name]] + [ABLATION]}
        elo = {m: row["elo"]["value"] for m, row in result["C1"].items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    args.out.with_suffix(".svg").write_text(svg(result["curve"], elo, result["base_K"]), encoding="utf-8", newline="\n")
    print(json.dumps({"D": result["D"], **result["verdict"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
