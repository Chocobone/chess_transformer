"""특성 정규화 (Task #16 단계 3)."""

import json

import numpy as np
import pytest

from src.style import norm
from src.style.features import FEATURES

F = len(FEATURES)
CONFIG = {"depth": 16, "shallow": 1, "features": list(FEATURES), "shard": 1000, "stockfish": "Stockfish 19",
          "stockfish_sha256": "ab", "limit": None}


def write(path, player, train, val=None, drop_val=False, **config):
    arrays = {"train_f": np.asarray(train, dtype=np.float32)}
    if not drop_val:
        arrays["val_f"] = np.zeros((2, F), np.float32) if val is None else np.asarray(val, np.float32)
    np.savez(path, **arrays, config=np.array(json.dumps({**CONFIG, "player": player, **config}, ensure_ascii=False)))
    return path


@pytest.fixture
def paths(tmp_path):
    rng = np.random.default_rng(1)
    return {player: write(tmp_path / f"{player}.npz", player, rng.normal(i, 1 + i, (50 * (i + 1), F)))
            for i, player in enumerate(("tal", "karpov", "smyslov"))}


def test_statistics_by_hand_with_equal_player_weight():
    # 기사 1: 0, 2 (평균 1). 기사 2: 5가 네 개 (평균 5). μ = 3이고 합친 평균 22/6이 아니다
    one, two = np.repeat([[0.0], [2.0]], F, axis=1), np.full((4, F), 5.0)
    mu, sigma = norm.statistics([one, two])
    assert np.allclose(mu, 3)
    assert np.allclose(sigma ** 2, ((9 + 1) / 2 + 4) / 2)  # 공통 μ에서 잰 값의 평균


def test_repeating_one_players_moves_does_not_change_statistics():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, (30, F)), rng.normal(2, 3, (20, F))
    for first, second in zip(norm.statistics([a, b]), norm.statistics([np.concatenate([a] * 5), b])):
        assert np.allclose(first, second)


def test_normalized_train_has_zero_mean_and_unit_variance(paths):
    result = norm.build(paths)
    mu, sigma = np.array(result["mu"]), np.array(result["sigma"])
    tilde = [norm.normalize(norm.read_train(path)[0], mu, sigma) for path in paths.values()]
    assert tilde[0].dtype == np.float32
    assert np.allclose(np.mean([t.mean(axis=0) for t in tilde], axis=0), 0, atol=1e-6)
    assert np.allclose(np.mean([(t ** 2).mean(axis=0) for t in tilde], axis=0), 1, atol=1e-5)


def test_components_are_independent():
    f = np.array([[0.0, 10, -1, 5], [2.0, 30, 1, 6]])
    mu, sigma = norm.statistics([f])
    assert mu.tolist() == [1, 20, 0, 5.5] and sigma.tolist() == [1, 10, 1, 0.5]


def test_val_is_not_used(tmp_path):
    train = np.random.default_rng(0).normal(size=(20, F))
    plain = norm.build({"tal": write(tmp_path / "a.npz", "tal", train)})
    broken = norm.build({"tal": write(tmp_path / "b.npz", "tal", train, val=np.full((3, F), np.nan))})
    without = norm.build({"tal": write(tmp_path / "c.npz", "tal", train, drop_val=True)})
    for other in (broken, without):
        assert other["mu"] == plain["mu"] and other["sigma"] == plain["sigma"]


def test_zero_sigma_is_an_error():
    f = np.random.default_rng(0).normal(size=(10, F))
    f[:, 3] = 7
    with pytest.raises(ValueError, match=FEATURES[3]):
        norm.statistics([f])


def test_same_constant_within_each_player_but_different_between_is_not_zero():
    _, sigma = norm.statistics([np.zeros((3, F)), np.full((3, F), 2.0)])
    assert np.allclose(sigma, 1)


@pytest.mark.parametrize("change, match", [
    ({"limit": 5}, "시험용"), ({"features": list(FEATURES[::-1])}, "성분"), ({"player": "karpov"}, "karpov"),
])
def test_rejects_wrong_file(tmp_path, change, match):
    train = np.random.default_rng(0).normal(size=(10, F))
    path = write(tmp_path / "a.npz", **{"player": "tal", "train": train, **change})
    with pytest.raises(ValueError, match=match):
        norm.build({"tal": path})


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_rejects_non_finite(tmp_path, bad):
    train = np.random.default_rng(0).normal(size=(10, F))
    train[4, 2] = bad
    with pytest.raises(ValueError, match="유한"):
        norm.build({"tal": write(tmp_path / "a.npz", "tal", train)})


def test_rejects_empty(tmp_path):
    with pytest.raises(ValueError, match="값이 없"):
        norm.build({"tal": write(tmp_path / "a.npz", "tal", np.zeros((0, F)))})


@pytest.mark.parametrize("shape", [(10,), (10, F - 1), (10, F + 1), (10, F, 1)])
def test_rejects_wrong_shape(tmp_path, shape):
    train = np.random.default_rng(0).normal(size=shape)
    with pytest.raises(ValueError, match="성분"):
        norm.read_train(write(tmp_path / "a.npz", "tal", train))


@pytest.mark.parametrize("key, value", [("depth", 14), ("stockfish_sha256", "cd"), ("shallow", 2)])
def test_rejects_different_label_settings(tmp_path, key, value):
    train = np.random.default_rng(0).normal(size=(10, F))
    paths = {"tal": write(tmp_path / "a.npz", "tal", train),
             "karpov": write(tmp_path / "b.npz", "karpov", train, **{key: value})}
    with pytest.raises(ValueError, match=key):
        norm.build(paths)


def test_save_and_load_round_trip(paths, tmp_path):
    result = norm.build(paths)
    target = tmp_path / "style" / "norm.json"
    norm.save(result, target)
    mu, sigma = norm.load(target)
    assert mu.tolist() == result["mu"] and sigma.tolist() == result["sigma"]
    assert b"\r" not in target.read_bytes()
    assert [s["train_moves"] for s in result["players"].values()] == [50, 100, 150]
    assert result["label"]["depth"] == 16
    assert all(len(s["features_sha256"]) == 64 for s in result["players"].values())
    changed = {**result, "features": list(FEATURES[::-1])}
    norm.save(changed, target)
    with pytest.raises(ValueError, match="성분"):
        norm.load(target)
