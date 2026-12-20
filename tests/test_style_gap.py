"""스타일 항 재설계의 진단 (Task #20 단계 1)."""

import numpy as np
import pytest

from src.eval import stats
from src.style import gap


def table(*rows):
    return {f"k{i}": {"value": v, "corrected": [v - w, v + w]} for i, (v, w) in enumerate(rows)}


def test_policy_gap_by_hand():
    f = np.array([[1.0, 0.0], [3.0, 2.0], [5.0, 1.0]])
    log_pi = np.log([0.25, 0.75, 1.0])
    got = gap.policy_gap(f, log_pi, np.array([0, 2, 3]), np.array([0, 0]))
    assert np.allclose(got, [[1 - 2.5, 0 - 1.5], [0, 0]])


def test_games_mean_weights_positions_equally():
    games = gap.Games.of(np.array([[1.0], [2.0], [6.0]]), np.array([7, 7, 9]))
    assert games.counts.tolist() == [2, 1]
    assert np.allclose(games.mean(), [3.0])
    assert np.allclose(games.boot(np.array([[2.0, 0.0], [1.0, 1.0]])), [[1.5], [3.0]])


def test_corrected_interval_is_wider():
    boot = np.random.default_rng(0).normal(size=(10000, 4))
    for one in gap.summarize(np.zeros(4), boot).values():
        assert one["corrected"][0] < one["interval"][0] < 0 < one["interval"][1] < one["corrected"][1]


def test_remaining_needs_two_players_both_seeds_and_same_sign():
    yes, no = table((1, 0.5), (0, 1)), table((0.2, 0.5), (0, 1))
    flipped = table((-1, 0.5), (0, 1))
    assert gap.remaining({"a": [yes, yes], "b": [yes, yes], "c": [no, no]})["holds"]
    assert not gap.remaining({"a": [yes, yes], "b": [yes, no], "c": [no, no]})["holds"]
    assert not gap.remaining({"a": [yes, yes], "b": [yes, flipped], "c": [no, no]})["holds"]


@pytest.mark.parametrize("early, late, holds", [((1, 0), (2, 0), True), ((1, 0), (-1, 0), False)])
def test_distinct_needs_same_sign_in_both_eras(early, late, holds):
    assert gap.distinct(table((1, 0.5), (0, 1)), np.array(early), np.array(late))["holds"] is holds


def test_distinct_ignores_components_whose_interval_contains_zero():
    assert not gap.distinct(table((0.1, 0.5)), np.array([1.0]), np.array([1.0]))["holds"]


def test_decision():
    assert "단계 2" in gap.decision(True, False) and "κ" not in gap.decision(True, True)
    assert "κ > 0" in gap.decision(False, True)
    assert "멈추고" in gap.decision(False, False)


@pytest.mark.parametrize("size, low, high", [(1.0, 0.99, 1.0), (0.01, 0.0, 0.2)])
def test_a5_power_is_high_for_large_gap_and_low_for_small_gap(size, low, high):
    rng = np.random.default_rng(0)
    values = rng.normal(size=(20000, 4)) + [size, 0, 0, 0]
    result = gap.a5_power(values, np.repeat(np.arange(1000), 20), 100, trials=100, n_boot=200)
    assert low <= result["통과"] <= high and np.isclose(sum(result.values()), 1)


def test_late_half_uses_games_not_positions():
    # 대국 연도 1960(국면 8개), 1970, 1980. 중앙값은 1970이다
    year = np.array([1960] * 8 + [1970, 1980], dtype=float)
    assert gap.late_half(year, np.array([0] * 8 + [1, 2])).tolist() == [False] * 9 + [True]


def test_intervals_cover_the_truth():
    rng = np.random.default_rng(1)
    hits = 0
    for trial in range(100):
        shift = rng.normal(size=(60, 1)).repeat(10, axis=0)
        games = gap.Games.of(0.3 + shift + rng.normal(size=(600, 1)), np.arange(60).repeat(10))
        boot = games.boot(stats.resample_weights(60, 500, rng))
        low, high = np.percentile(boot, [2.5, 97.5])
        hits += low < 0.3 < high
    assert hits >= 87
