"""파일럿 규칙 ①~④ (Task #20)."""

import json

import numpy as np
import pytest

from src.eval import metrics, pilot20
from tests.test_style_b6 import make_dump

MODELS = ("P1", "P2", "P3", "P4", "P5", "P6")
GOAL = [0.03, 0.0, 0.0, 0.0]


def log(shifts, capped=0, every=20):
    """기록마다 (이동량, 국면 수)."""
    return [{"type": "baseline"}] + [
        {"type": "train", "step": every * (i + 1), "style_shift": shift, "style_positions": n, "style_updates": every,
         "style_capped": capped, "style_v": [0.1, 0, 0, 0]} for i, (shift, n) in enumerate(shifts)]


def test_tail_uses_only_last_fifth_and_weights_positions():
    far, a, b = [9.0] * 4, [0.02, 0, 0, 0], [0.05, 0, 0, 0]
    records = log([(far, 100)] * 8 + [(a, 100), (b, 50)], capped=0)
    out = pilot20.rule1(records, 200, GOAL)
    assert out["shift"][0] == pytest.approx((0.02 * 100 + 0.05 * 50) / 150) and out["updates"] == 40 and out["pass"]
    # 80% 지점에 걸친 기록은 쓰지 않는다 (190의 80% = 152)
    records[-1] |= {"step": 190, "style_updates": 10}
    assert pilot20.tail_shift(records, 190)["updates"] == 30


@pytest.mark.parametrize("shift, capped, passes", [(0.0499, 0, True), (0.0501, 0, False), (0.03, 1, False)])
def test_rule1_limits(shift, capped, passes):
    records = log([([shift, 0, 0, 0], 100)] * 10, capped=capped)  # 상한 1/20 = 5%는 만족이 아니다
    assert pilot20.rule1(records, 200, GOAL)["pass"] is passes


def tilt(data, model, source, u):
    """source 정책을 exp(u · f̃)로 기울인 모델."""
    z = data.log_pi[source] + data.features @ np.array(u, float)
    top = np.maximum.reduceat(z, data.offsets[:-1])
    p = np.exp(z - np.repeat(top, np.diff(data.offsets)))
    data.log_pi[model] = np.log(p / np.repeat(np.add.reduceat(p, data.offsets[:-1]), np.diff(data.offsets)))


def test_rule2_matches_hand_calculation():
    data = make_dump(positions=300, games=30, models=("P1",))
    tilt(data, "P5", "P1", [0.2, 0, 0, 0])
    contrast = np.array([0.04, 0.0, 0.03, 0.0])
    rows = [i for i in range(300) if data.ply[i] >= 20]
    moved, before = [], []
    for i in rows:
        s = slice(data.offsets[i], data.offsets[i + 1])
        p = {m: np.exp(data.log_pi[m][s]) @ data.features[s] for m in ("P5", "P1", "base")}
        moved.append(p["P5"] - p["P1"])
        before.append(p["P1"] - p["base"])
    direction = np.array([0.8, 0, 0.6, 0])
    value = np.mean(moved, axis=0) @ direction
    for scale, passes in ((1.9, True), (2.1, False)):  # 필요한 이동의 1/1.9, 1/2.1만큼 움직였다
        goal = np.mean(before, axis=0) + direction * value * scale
        out = pilot20.rule2(data, 0, "P5", "P1", goal, contrast, 500)
        assert out["value"] == pytest.approx(value) and out["needed"] == pytest.approx(value * scale)
        assert out["low"] > 0 and out["pass"] is passes
    reverse = pilot20.rule2(data, 0, "P1", "P5", np.mean(before, axis=0), contrast, 500)
    assert reverse["high"] < 0 and not reverse["pass"]


def test_study_rows_need_ply_and_two_moves():
    data = make_dump()
    data.offsets = np.concatenate([[0], np.cumsum(np.where(np.arange(len(data.ply)) % 3 == 0, 1, 2))])
    rows = pilot20.study_rows(data, 1)
    assert len(rows) and all(data.player[rows] == 1) and all(data.ply[rows] >= 20) and all(rows % 3 != 0)


@pytest.fixture(scope="module")
def judged():
    style = make_dump(positions=300, games=30, models=())
    style.log_pi = {"base": style.log_pi["base"]}
    u = {"P1": [0.05, 0, 0, 0], "P2": [0, 0, 0, 0.05], "P3": [0.06, 0, 0, 0], "P4": [0, 0, 0, 0.06],
         "P5": [0.2, 0, 0, 0], "P6": [0, 0, 0, 0.2]}
    for model, tilted in u.items():
        tilt(style, model, "base", tilted)
    expected = {m: style.expected(m) - style.expected("base") for m in u}
    targets, logs = {}, {}
    for p, (name, models) in zip((0, 2), pilot20.PILOT.items()):
        rows = pilot20.study_rows(style, p)
        shift = {k: expected[m][rows].mean(axis=0) for k, m in models.items()}
        targets[name] = {"gap": shift[0.0].tolist(), "contrast": (shift[1.0] - shift[0.0]).tolist()}
        logs |= {models[k]: (log([(shift[k].tolist(), 100)] * 10), 200) for k in (0.0, 1.0)}
    regret = np.full(style.offsets[-1], 0.001)
    data = metrics.Data(style.player, style.game, style.ply, style.offsets, style.target, regret,
                        style.ply >= 20, style.log_pi)
    return data, style, logs, targets


def test_judge_recommends_only_when_every_rule_holds(judged):
    data, style, logs, targets = judged
    result = pilot20.judge(data, style, logs, targets, n_boot=300)
    assert [list(result["models"][m]["rules"]) for m in ("P3", "P5")] == [["1", "3", "4"], ["1", "2", "3", "4"]]
    assert result["models"]["P5"]["rules"]["2"]["share"] == pytest.approx(1.0)
    expected_failures = [f"{m} {r}" for m in ("P5", "P6") for r, v in result["models"][m]["rules"].items() if not v["pass"]]
    assert result["failed"] == expected_failures and result["recommend"] is (not expected_failures)
    assert not any(f.endswith((" 1", " 2", " 4")) for f in result["failed"])
    # κ = 0이 목표에서 멈추지 않으면 권고하지 않는다
    broken = {**logs, "P4": (log([([1.0, 0, 0, 0], 100)] * 10), 200)}
    assert "P4 1" in pilot20.judge(data, style, broken, targets, n_boot=300)["failed"]


def test_judge_rules_3_and_4(judged):
    data, style, logs, targets = judged
    same = {**data.log_pi, "P5": data.log_pi["P1"]}
    copy = metrics.Data(data.player, data.game, data.ply, data.offsets, data.target, np.full_like(data.regret, 0.03), data.new, same)
    rules = pilot20.judge(copy, style, logs, targets, n_boot=300)["models"]["P5"]["rules"]
    assert rules["3"]["value"] == 0 and rules["3"]["pass"]
    assert not rules["4"]["pass"] and rules["4"]["value"] == pytest.approx(0.03)


def test_report_and_json(judged):
    data, style, logs, targets = judged
    result = pilot20.judge(data, style, logs, targets, n_boot=100)
    json.dumps(result, allow_nan=False)
    text = pilot20.report(result)
    assert all(f"| {m} |" in text for m in MODELS) and "본 학습" in text and "기풍 주입이 성공" in text
