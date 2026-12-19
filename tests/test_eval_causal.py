"""주장 D의 계산 (Task #19)."""

import numpy as np
import pytest

from src.eval import causal
from src.eval.causal import CURVE, SEED0
from src.style.b6 import StyleDump

F = 4
W = np.tile([1.0, 0, 0, 0], (3, 1))
PER, GAMES = 240, 40


def make(rate: dict[str, float] | None = None, flip=False) -> StyleDump:
    """국면마다 수 2개. 0번 수의 f̃ = 0, 1번 수의 f̃ = w 방향 1. 모델은 rate 비율의 국면에서 1번 수를 고른다."""
    rates = {m: r for name in CURVE for m, r in zip(CURVE[name], (0.2, 0.5, 0.8))}
    rates.update({"R7": 0.65, **{m: 0.21 for m in SEED0.values()}, **(rate or {})})
    n = PER * 3
    features = np.zeros((n * 2, F))
    features[1::2, 0] = -1.0 if flip else 1.0
    features[:, 1:] = np.random.default_rng(9).normal(scale=0.01, size=(n * 2, F - 1))
    order = np.random.default_rng(0).permutation(n) / n  # 같은 순서를 쓰므로 비율이 크면 포함 관계다
    log_pi = {"base": np.full(n * 2, np.log(0.5))}
    for model, r in rates.items():
        one = order < r
        log_pi[model] = np.log(np.stack([np.where(one, 0.01, 0.99), np.where(one, 0.99, 0.01)], 1).reshape(-1))
    return StyleDump(np.repeat(np.arange(3), PER), np.tile(np.repeat(np.arange(GAMES), PER // GAMES), 3), np.full(n, 30),
                     np.arange(n + 1) * 2, np.zeros(n, int), features, log_pi)


def losses(**override) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(1)
    base = {m: 0.010 for m in causal.all_models()}
    base.update({"R3": 0.012, "R4": 0.014, "R7": 0.040, **override})
    return {m: np.clip(v + rng.normal(scale=0.002, size=PER * 3), 0, None) for m, v in base.items()}


def test_designed_effect_passes_everywhere():
    result = causal.causal(make(), W, losses(), n_boot=400)
    assert result["verdict"] == {"D1": "통과", "D2": "통과", "D3": "통과", "D6": "통과", "D8": "통과"}
    assert result["D"] == "통과"
    tal = result["curve"]["tal"]
    assert tal["R3"]["S"]["value"] > tal["R1"]["S"]["value"] and "R7" in tal and "R7" not in result["curve"]["karpov"]
    assert np.isclose(result["D8"]["margins"]["D1 tal"]["value"],
                      result["D1"]["K_diff"]["value"] - max(result["seed_diff"]["K"].values()))
    assert len(result["D8"]["margins"]) == 7


def test_no_effect_holds_and_reverse_fails():
    flat = make({m: 0.2 for name in CURVE for m in CURVE[name]})
    result = causal.causal(flat, W, losses(), n_boot=300)
    assert result["verdict"]["D2"] == "판정 보류" and result["verdict"]["D3"] == "판정 보류"
    assert result["D8"]["margins"]["D2 tal a1-0"]["verdict"] == "실패"  # 효과 0 < seed 차이
    down = make({"R3": 0.15, "R4": 0.05})
    result = causal.causal(down, W, losses(R7=0.001), n_boot=300)
    assert result["D2"]["tal"]["verdict"] == "실패" and result["verdict"]["D2"] == "실패"
    assert result["D1"]["verdict"] == "실패" and result["D6"]["tal"]["verdict"] == "실패"
    assert result["D6"]["karpov"]["verdict"] == "통과" and result["D"] == "실패"


def test_d2_one_flat_step_holds():
    result = causal.causal(make({"R3": 0.5, "R4": 0.5}), W, losses(), n_boot=300)
    assert result["D2"]["tal"]["verdict"] == "판정 보류" and result["D2"]["karpov"]["verdict"] == "통과"


def test_d3_direction_and_out_of_range():
    assert causal.causal(make(), W, losses(R7=0.002), n_boot=300)["D3"]["verdict"] == "실패"
    out = causal.causal(make({"R7": 0.95}), W, losses(), n_boot=100)["D3"]
    assert out["verdict"] == "판정 보류" and "범위" in out["reason"]
    near = causal.causal(make({"R7": 0.795}), W, losses(), n_boot=300)["D3"]  # 끝 가까이: 일부 반복이 범위 밖일 수 있다
    assert near["not_interpolable"] >= 0 and near["diff"]["low"] <= near["diff"]["high"]


def test_interpolate():
    s, k = [0.0, 1.0, 3.0], [0.1, 0.2, 0.6]
    at = np.array([0.0, 0.5, 1.0, 2.0, 3.0])
    assert np.allclose(causal.interpolate(np.tile(s, (5, 1)), np.tile(k, (5, 1)), at), [0.1, 0.15, 0.2, 0.4, 0.6])
    assert np.isnan(causal.interpolate(s, k, 3.1)[0]) and np.isnan(causal.interpolate(s, k, -0.1)[0])
    assert np.isnan(causal.interpolate([0.0, 3.0, 1.0], k, 0.5)[0])  # 단조 증가가 아니다
    assert np.isnan(causal.interpolate([0.0, 0.0, 1.0], k, 0.0)[0])


def test_wide_interval_widens_both_ends():
    boot = np.arange(1000.0)
    assert np.allclose([causal.wide_interval(0, boot).low, causal.wide_interval(0, boot).high],
                       np.percentile(boot, [2.5, 97.5]))
    few = boot.copy()
    few[500:510] = np.nan
    iv = causal.wide_interval(0, few)
    assert iv.low < np.nanpercentile(few, 2.5) and iv.high > np.nanpercentile(few, 97.5)
    many = boot.copy()
    many[:30] = np.nan
    assert causal.wide_interval(0, many).low == -np.inf and causal.wide_interval(0, many).high == np.inf


def test_random_cosines_match_theory():
    # 4차원 단위 구면: P(cos > x) = (arccos x − x√(1−x²)) / π
    x = np.percentile(causal.random_cosines(np.array([0.2, 0.9, 0.3, 0.1])), 95)
    assert abs((np.arccos(x) - x * np.sqrt(1 - x * x)) / np.pi - 0.05) < 0.006


def test_svg_is_well_formed():
    import xml.dom.minidom
    result = causal.causal(make(), W, losses(), n_boot=50)
    elo = {m: -10.0 * i for i, m in enumerate(causal.all_models())}
    for values in (elo, None):
        text = causal.svg(result["curve"], values, 0.0096)
        xml.dom.minidom.parseString(text.encode("utf-8"))
        assert "nan" not in text and text.count("<polyline") == (6 if values else 3)


@pytest.mark.parametrize("verdicts,expected", [(["통과", "통과"], "통과"), (["통과", "판정 보류"], "판정 보류"),
                                               (["판정 보류", "실패"], "실패")])
def test_combine(verdicts, expected):
    assert causal.combine(verdicts) == expected
