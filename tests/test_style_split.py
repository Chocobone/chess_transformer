"""스타일 항 v2의 분할, 목표값, 모의실험 (Task #20 단계 2)."""

import json

import numpy as np
import pytest

from src.players import PLAYERS
from src.style import fit, gap, simulate, split, target
from src.train.train import lr_factor
from tests.test_style_fit import synthetic

MOVES = ["e2e4", "d2d4", "g1f3"]


@pytest.fixture
def source(tmp_path):
    """기사마다 대국 40개, 국면 3개씩. 합법수 수와 값은 국면마다 다르다."""
    rng = np.random.default_rng(0)
    for player in PLAYERS:
        folder = tmp_path / "src" / player
        folder.mkdir(parents=True)
        records = [{"fen": f"{player}{g}-{k} w - - 0 1", "move": MOVES[k], "ply": 18 + 2 * k, "game_id": g * 7}
                   for g in range(40) for k in range(3)]
        (folder / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8", newline="\n")
        counts = rng.integers(1, 6, len(records))
        offsets = np.concatenate([[0], np.cumsum(counts)])
        actions = rng.integers(0, 1968, offsets[-1]).astype(np.int16)
        np.savez(folder / "base_q_136M.npz", train_offsets=offsets, train_actions=actions,
                 train_q=rng.random(offsets[-1]), val_offsets=np.array([0]))
        np.savez(folder / "features.npz", train_offsets=offsets, train_actions=actions,
                 train_f=rng.random((offsets[-1], 4)), config=np.array(json.dumps({"player": player})))
    return tmp_path / "src"


def test_assign_is_a_partition_and_deterministic():
    groups = split.assign([3, 3, 1, 2] + list(range(10, 110)))
    sizes = {name: len(g) for name, g in groups.items()}
    assert sizes == {"confirm": 5, "dev": 5, "train": 93}
    assert not groups["dev"] & groups["confirm"] and not groups["train"] & (groups["dev"] | groups["confirm"])
    assert groups == split.assign(list(range(10, 110)) + [1, 2, 3])


def test_split_keeps_every_position_with_its_own_moves(source, tmp_path):
    out = tmp_path / "out"
    info = split.build(source, out)
    for player in PLAYERS:
        whole = np.load(source / player / "features.npz")
        lines = (source / player / "train.jsonl").read_text(encoding="utf-8").splitlines()
        seen = []
        for folder, name in ((out / player, "train"), (out / player, "val"), (out / "confirm" / player, "val")):
            part, q = np.load(folder / "features.npz"), np.load(folder / "base_q_136M.npz")
            rows = (folder / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
            assert len(rows) == len(part[f"{name}_offsets"]) - 1
            assert np.array_equal(part[f"{name}_offsets"], q[f"{name}_offsets"])
            for i, line in enumerate(rows):
                j = lines.index(line)
                a, b = part[f"{name}_offsets"][i:i + 2], whole["train_offsets"][j:j + 2]
                assert np.array_equal(part[f"{name}_f"][slice(*a)], whole["train_f"][slice(*b)])
                assert np.array_equal(part[f"{name}_actions"][slice(*a)], whole["train_actions"][slice(*b)])
            seen.append({json.loads(line)["game_id"] for line in rows})
        assert sum(map(len, seen)) == len(set.union(*seen)) == 40
        assert info["players"][player]["games"] == {"confirm": 2, "dev": 2, "train": 36}
        assert "train_f" not in np.load(out / "confirm" / player / "features.npz").files


def test_split_is_reproducible_and_hash_sees_changes(source, tmp_path):
    first, second = split.build(source, tmp_path / "a"), split.build(source, tmp_path / "b")
    assert first == second
    arrays = {"x": np.arange(6).reshape(2, 3)}
    assert split.digest_arrays(arrays) != split.digest_arrays({"x": np.arange(6).reshape(3, 2)})
    assert split.digest_arrays(arrays) != split.digest_arrays({"x": np.arange(6).reshape(2, 3) + 1})


def test_target_formula():
    content = {"gap": [0.1, 0.2], "contrast": [0.05, -0.1]}
    assert np.allclose(target.target(content, 0), [0.1, 0.2]) and np.allclose(target.target(content, 2), [0.2, 0.0])


def test_repository_targets_are_consistent():
    contents = [json.loads(target.target_path(p).read_text(encoding="utf-8")) for p in PLAYERS]
    assert np.allclose(np.sum([c["contrast"] for c in contents], axis=0), 0, atol=1e-12)
    for c in contents:
        assert np.allclose(np.array(c["gap"]) - c["common"], c["contrast"])
        assert c["sha256"]["norm"] == fit.sha256(fit.style_norm.NORM_PATH)


def test_update_v_moves_toward_goal_and_respects_cap():
    v = simulate.update_v(np.zeros(2), np.array([0.1, 0.0]), 0.5, np.array([0.0, 0.2]), 2.0, 10)
    assert np.allclose(v, [-0.1, 0.2])
    assert np.isclose(np.linalg.norm(simulate.update_v(np.array([3.0, 4.0]), np.zeros(2), 1, np.zeros(2), 1, 2.0)), 2.0)


def test_learning_rate_matches_training():
    assert all(simulate.learning_rate(s, 20, 300) == lr_factor(s, 20, 300) for s in range(310))


@pytest.fixture(scope="module")
def pool20():
    sample = synthetic([1.0, 0.1, -0.05, 0, 0.1], positions=4000, games=200)
    g = gap.policy_gap(sample.x[:, 1:], sample.x[:, 0], sample.offsets, sample.target).mean(axis=0)
    return simulate.Pool20(sample, 0.75, 40000), g


@pytest.mark.parametrize("start", [0.0, 0.6])
def test_simulation_reaches_goal_from_below_and_above(pool20, start):
    data, g = pool20
    goal = g + [0.05, 0, 0, -0.05]
    result = simulate.simulate(data, goal, 0.3, 50, 0, vmax=10, u0=np.full(4, start))
    assert result["mean_distance"] < 0.02


def test_equilibrium_balances_imitation_and_style(pool20):
    data, g = pool20
    goal = g + [0.05, 0, 0, -0.05]
    u, v = simulate.equilibrium(data, goal, g)
    mean, cov = data.moments(np.arange(len(data.f)), u)
    assert np.allclose((mean - data.base).mean(axis=0), goal, atol=1e-8)
    assert np.allclose((data.chosen - mean).mean(axis=0) + cov @ v, 0, atol=1e-8)
    assert v[0] > 0 > v[3]


def test_equilibrium_needs_no_push_when_goal_is_the_real_gap(pool20):
    data, g = pool20
    u, v = simulate.equilibrium(data, g, g)
    assert np.linalg.norm(v) < 1e-9
    assert np.allclose((data.moments(np.arange(len(data.f)), u)[0] - data.base).mean(axis=0), g, atol=1e-8)


def grid(distance):
    """distance(κ, η, T) → 평균 거리. 나머지 값은 문턱 안이다."""
    return {(p, k, e, time): {"mean_distance": distance(k, e, time), "rms_distance": 0.01, "capped": 0.0, "v_size": 0.1}
            for p in simulate.PLAYERS for k in simulate.KAPPAS for e in (0.0, *simulate.ETAS) for time in simulate.TIMES}


def test_choose_takes_smallest_eta_that_passes_required_times():
    good = grid(lambda k, e, time: 0.5 if time == 800 else 0.012 if k == 0 else 0.019 if e >= 0.03 else 0.021)
    assert simulate.choose(good) == 0.03  # T = 800은 보지 않는다
    good["tal", 1.0, 0.03, 200]["rms_distance"] = 0.031
    assert simulate.choose(good) == 0.1
    good["smyslov", 0.0, 0.1, 50]["capped"] = 0.05
    assert simulate.choose(good) == 0.3


def test_choose_compares_kappa_zero_with_no_style_term():
    assert simulate.choose(grid(lambda k, e, time: 0.01 if k else 0.030 + (0.004 if e else 0))) == 0.003
    assert simulate.choose(grid(lambda k, e, time: 0.01 if k else 0.010 + (0.006 if e else 0))) is None


def test_average_groups_by_condition():
    run = {"player": "tal", "kappa": 1.0, "eta": 0.1, "time": 50, "rms_distance": 0, "capped": 0, "v_size": 0}
    cells = simulate.average([{**run, "mean_distance": 0.01}, {**run, "mean_distance": 0.03}])
    assert np.isclose(cells["tal", 1.0, 0.1, 50]["mean_distance"], 0.02) and len(cells) == 1
