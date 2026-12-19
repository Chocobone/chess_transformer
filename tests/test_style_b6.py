"""B6 판정 k와 A5·A6 (Task #16 단계 6)."""

import json

import numpy as np
import pytest

from src.model.actions import MOVE_TO_ACTION
from src.players import PLAYERS
from src.style import a56, b6
from src.style.features import FEATURES

F = len(FEATURES)
MOVES = ["e2e4", "d2d4", "g1f3", "c2c4", "b1c3"]
ACTIONS = sorted(MOVE_TO_ACTION[m] for m in MOVES)
BY_ACTION = {MOVE_TO_ACTION[m]: m for m in MOVES}


def make_dump(positions=60, games=6, seed=0, models=("R1",)) -> b6.StyleDump:
    """세 기사 val을 이어 붙인 작은 덤프 (메모리 안)."""
    rng = np.random.default_rng(seed)
    n = positions * len(PLAYERS)
    counts = rng.integers(2, 6, n)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    player = np.repeat(np.arange(len(PLAYERS)), positions)
    game = np.tile(np.repeat(np.arange(games), positions // games), len(PLAYERS))
    log_pi = {}
    for model in ("base", *models):
        logits = rng.normal(size=offsets[-1])
        owner = np.repeat(np.arange(n), counts)
        z = np.exp(logits - np.maximum.reduceat(logits, offsets[:-1])[owner])
        log_pi[model] = np.log(z / np.add.reduceat(z, offsets[:-1])[owner])
    return b6.StyleDump(player, game, rng.integers(0, 60, n), offsets, np.array([rng.integers(0, c) for c in counts]),
                        rng.normal(size=(offsets[-1], F)), log_pi)


# --- 국면 값 ---

def test_chosen_expected_and_actual_by_hand():
    data = b6.StyleDump(player=np.array([0, 0]), game=np.array([0, 0]), ply=np.array([0, 1]),
                        offsets=np.array([0, 2, 5]), target=np.array([1, 0]),
                        features=np.arange(10.0).reshape(5, 2),
                        log_pi={"base": np.log([0.25, 0.75, 0.5, 0.25, 0.25]),
                                "m": np.log([0.6, 0.4, 0.2, 0.2, 0.6])})
    assert data.chosen("m").tolist() == [[0, 1], [8, 9]]
    assert np.allclose(data.expected("base"), [[0.25 * 0 + 0.75 * 2, 0.25 * 1 + 0.75 * 3],
                                               [0.5 * 4 + 0.25 * 6 + 0.25 * 8, 0.5 * 5 + 0.25 * 7 + 0.25 * 9]])
    assert data.actual().tolist() == [[2, 3], [4, 5]]


def test_ties_take_first_move():
    data = b6.StyleDump(np.array([0]), np.array([0]), np.array([0]), np.array([0, 3]), np.array([0]),
                        np.arange(6.0).reshape(3, 2), {"m": np.log([0.4, 0.4, 0.2])})
    assert data.chosen("m").tolist() == [[0, 1]]


def test_scores_project_on_each_fingerprint():
    data = make_dump()
    w = np.random.default_rng(1).normal(size=(3, F))
    z = b6.scores(data, "R1", w)
    expected = (data.chosen("R1") - data.expected("base")) @ w.T
    assert z.shape == (len(data.target), 3) and np.allclose(z, expected)


# --- 묶음 분류 ---

def test_recall_and_confusion_by_hand():
    # 국면 5개, k = 2 → 묶음 2개 (마지막 국면은 버림). 묶음 1 합 [3, 0, 1] → 0, 묶음 2 합 [0, 5, 1] → 1
    z = np.array([[1, 0, 0], [2, 0, 1], [0, 2, 0], [0, 3, 1], [9, 9, 9]], dtype=float)
    index = np.arange(5)
    assert b6.recall(z, index, 2, own=0) == 0.5
    assert b6.recall(z, index, 2, own=2) == 0.0
    assert b6.recall(z, np.array([2, 3, 0, 1, 4]), 4, own=1) == 1.0  # 묶음 1개, 합 [3, 5, 2] → 1
    matrix = b6.confusion({0: z, 1: z}, index, 2)
    assert matrix[0].tolist() == [0.5, 0.5, 0.0] and matrix[2].tolist() == [0, 0, 0]


def test_recall_uses_given_order():
    z = np.array([[5, 0, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0]], dtype=float)
    assert b6.recall(z, np.array([0, 1, 2, 3]), 2, own=1) == 0.5
    assert b6.recall(z, np.array([1, 2, 0, 3]), 2, own=1) == 0.5
    assert b6.recall(z, np.array([1, 2, 3, 0]), 3, own=1) == 1.0
    # 묶음은 주어진 순서대로 나눈다: {0, 2}, {1, 3}은 둘 다 동률 → 앞 기사, 정렬하면 {0, 1}, {2, 3}이 된다
    z = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0]], dtype=float)
    assert b6.recall(z, np.array([0, 2, 1, 3]), 2, own=0) == 1.0


def test_choose_k_rule():
    curve = {"10": {"max_width": 0.06}, "25": {"max_width": 0.09}, "50": {"max_width": 0.125}, "100": {"max_width": 0.2}}
    assert b6.choose_k(curve) == 25  # 폭 기준을 지키는 k 중 가장 큰 k (기준 문서 4.4절 정정)
    assert b6.choose_k({"10": {"max_width": 0.15}, "25": {"max_width": 0.05}, "50": {"max_width": 0.08}}) == 50
    assert b6.choose_k({"10": {"max_width": 0.1}}) == 10  # 폭 0.1은 통과
    assert b6.choose_k({"10": {"max_width": 0.11}, "25": {"max_width": 0.3}}) is None


def test_k_curve_finds_own_player_when_model_follows_fingerprint():
    # 모델이 자기 지문 방향으로 가장 높은 수를 고르면 묶음이 커질수록 재현율이 1에 가깝다
    data = make_dump(positions=120, games=12, models=("R1", "R8", "R2"))
    w = np.eye(3, F)
    for model, own in (("R1", 0), ("R8", 1), ("R2", 2)):
        data.log_pi[model] = 5.0 * data.features[:, own]
    adapters = {"tal": "R1", "karpov": "R8", "smyslov": "R2"}
    curve = b6.k_curve(data, w, adapters, ks=(1, 10), n_boot=50)
    assert set(curve) == {"1", "10"}
    for row in curve["10"]["adapters"].values():
        assert row["recall"] > 0.9 and row["interval"][0] <= row["boot_mean"] <= row["interval"][1]
    assert curve["10"]["bundles"] == 36 and np.allclose(np.sum(curve["10"]["confusion"], axis=1), 1)


def test_k_curve_is_reproducible():
    data = make_dump(models=("R1", "R8", "R2"))
    w = np.random.default_rng(0).normal(size=(3, F))
    first = b6.k_curve(data, w, ks=(5, 10), n_boot=30)
    assert first == b6.k_curve(data, w, ks=(5, 10), n_boot=30)
    assert first != b6.k_curve(data, w, ks=(5, 10), n_boot=30, seed=1)


def test_k_curve_resamples_whole_games(monkeypatch):
    data = make_dump(models=("R1", "R8", "R2"))
    group, _ = data.games()
    seen = []
    original = b6.recall
    monkeypatch.setattr(b6, "recall", lambda z, index, k, own: seen.append(index) or original(z, index, k, own))
    b6.k_curve(data, np.ones((3, F)), ks=(5,), n_boot=5)
    repeated = False
    for index in seen[1:]:
        counts = np.bincount(index, minlength=len(group))
        for g in np.unique(group[index]):
            assert len(set(counts[group == g])) == 1  # 한 대국의 국면은 같은 횟수로 들어간다
        repeated |= bool((counts != 1).any())
    assert repeated  # 복원 추출이라 두 번 이상 뽑히거나 빠지는 대국이 있다


def test_judge_uses_curve_draws_and_thirds():
    data = make_dump(positions=120, games=12, models=("A", "B", "C"))
    adapters = {"tal": "A", "karpov": "B", "smyslov": "C"}
    w = np.eye(3, F)
    for own, model in enumerate("ABC"):
        data.log_pi[model] = 5.0 * data.features[:, own]
    result = b6.judge(data, w, adapters, k=10, n_boot=50)
    curve = b6.k_curve(data, w, adapters, ks=(5, 10), n_boot=50)["10"]  # k 목록이 달라도 같은 뽑기
    assert result["B6"] == "통과" and result["confusion"] == curve["confusion"]
    assert all(result["adapters"][p]["interval"] == curve["adapters"][p]["interval"] for p in PLAYERS)
    data.log_pi["C"] = data.log_pi["A"]  # 스미슬로프 어댑터가 탈처럼 둔다
    result = b6.judge(data, w, adapters, k=10, n_boot=50)
    assert result["adapters"]["smyslov"]["verdict"] == "실패" and result["B6"] == "실패"


# --- 파일 읽기 ---

def write_inputs(root, positions=8):
    """덤프 폴더와 기사별 데이터 폴더 (features.npz의 val, val.jsonl), norm.json."""
    rng = np.random.default_rng(0)
    dump, data_root = root / "dump", root / "data"
    dump.mkdir(parents=True)
    all_counts, targets, players = [], [], []
    for p, name in enumerate(PLAYERS):
        folder = data_root / name
        folder.mkdir(parents=True)
        counts = rng.integers(2, 6, positions)
        offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        actions = np.concatenate([ACTIONS[:c] for c in counts]).astype(np.int16)
        target = np.array([rng.integers(0, c) for c in counts])
        np.savez(folder / "features.npz", val_offsets=offsets, val_actions=actions,
                 val_f=rng.normal(size=(offsets[-1], F)).astype(np.float32),
                 config=np.array(json.dumps({"player": name, "features": list(FEATURES), "limit": None})))
        with open(folder / "val.jsonl", "w", encoding="utf-8") as out:
            for t in target:
                out.write(json.dumps({"move": BY_ACTION[ACTIONS[t]]}) + "\n")
        all_counts.append(counts)
        targets.append(target)
        players.append(np.full(positions, p))
    counts = np.concatenate(all_counts)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    np.savez(dump / "positions.npz", player=np.concatenate(players), game=np.tile(np.arange(positions) // 2, 3),
             ply=np.arange(3 * positions), offsets=offsets, target=np.concatenate(targets))
    for model in ("base", "R1"):
        np.savez(dump / f"{model}.npz", log_pi=np.log(np.full(offsets[-1], 0.25)))
    norm = root / "norm.json"
    norm.write_text(json.dumps({"features": list(FEATURES), "mu": [1, 0, 0, 0], "sigma": [2, 1, 1, 1]}))
    return dump, data_root, norm


def test_load_joins_players_in_order(tmp_path):
    dump, data_root, norm = write_inputs(tmp_path)
    data = b6.load(["R1"], dump, data_root, norm)
    raw = np.concatenate([np.load(data_root / name / "features.npz")["val_f"] for name in PLAYERS])
    assert np.allclose(data.features, (raw - [1, 0, 0, 0]) / [2, 1, 1, 1], atol=1e-6)
    assert set(data.log_pi) == {"base", "R1"}


def test_load_rejects_wrong_move_position(tmp_path):
    dump, data_root, norm = write_inputs(tmp_path)
    with np.load(dump / "positions.npz") as positions:
        arrays = {key: positions[key] for key in positions.files}
    arrays["target"] = arrays["target"].copy()
    arrays["target"][3] = (arrays["target"][3] + 1) % 2  # 둘째 수와 첫 수를 바꿔 가리킨다
    np.savez(dump / "positions.npz", **arrays)
    with pytest.raises(ValueError, match="기사 수 위치"):
        b6.load(["R1"], dump, data_root, norm)


def test_load_rejects_different_move_counts(tmp_path):
    dump, data_root, norm = write_inputs(tmp_path)
    path = data_root / "karpov" / "features.npz"
    with np.load(path) as cache:
        arrays = {key: cache[key] for key in cache.files}
    arrays["val_offsets"] = arrays["val_offsets"].copy()
    arrays["val_offsets"][1] += 1
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="karpov"):
        b6.load(["R1"], dump, data_root, norm)


def test_load_rejects_partial_feature_file_and_short_model(tmp_path):
    dump, data_root, norm = write_inputs(tmp_path)
    np.savez(dump / "R1.npz", log_pi=np.zeros(3))
    with pytest.raises(ValueError, match="R1"):
        b6.load(["R1"], dump, data_root, norm)
    path = data_root / "tal" / "features.npz"
    with np.load(path) as cache:
        arrays = {key: cache[key] for key in cache.files}
    arrays["config"] = np.array(json.dumps({"player": "tal", "features": list(FEATURES), "limit": 3}))
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="tal"):
        b6.load(["base"], dump, data_root, norm)


def test_load_fingerprints(tmp_path):
    for i, name in enumerate(PLAYERS):
        (tmp_path / f"w_{name}.json").write_text(json.dumps({"player": name, "features": list(FEATURES),
                                                               "w": [i, 1, 0, 0]}))
    assert b6.load_fingerprints(tmp_path).tolist() == [[0, 1, 0, 0], [1, 1, 0, 0], [2, 1, 0, 0]]
    (tmp_path / "w_karpov.json").write_text(json.dumps({"player": "tal", "features": list(FEATURES), "w": [0] * F}))
    with pytest.raises(ValueError, match="karpov"):
        b6.load_fingerprints(tmp_path)


# --- A5·A6 ---

def test_wasserstein_matches_sorted_difference_and_repeats():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=40), rng.normal(1, 2, size=40)
    assert np.isclose(a56.wasserstein(x, y, np.ones((1, 40)))[0], np.mean(np.abs(np.sort(x) - np.sort(y))))
    weights = rng.integers(0, 4, (3, 40)).astype(float)
    for b in range(3):
        rx, ry = np.repeat(x, weights[b].astype(int)), np.repeat(y, weights[b].astype(int))
        assert np.isclose(a56.wasserstein(x, y, weights[b:b + 1])[0], np.mean(np.abs(np.sort(rx) - np.sort(ry))))
    # 같은 값이 많은 (정수) 성분
    x, y = rng.integers(-3, 3, 50).astype(float), rng.integers(-1, 4, 50).astype(float)
    assert np.isclose(a56.wasserstein(x, y, np.ones((1, 50)))[0], np.mean(np.abs(np.sort(x) - np.sort(y))))


def test_a5_distance_by_hand():
    # 국면 2개. 실제 수 f̃ = [2, 3], [4, 5] → μ_p = [3, 4]
    data = b6.StyleDump(player=np.array([0, 0]), game=np.array([0, 1]), ply=np.array([30, 30]),
                        offsets=np.array([0, 2, 5]), target=np.array([1, 0]),
                        features=np.arange(10.0).reshape(5, 2),
                        log_pi={"base": np.log([0.5, 0.5, 1 / 3, 1 / 3, 1 / 3]),
                                "R1": np.log([0.5, 0.5, 1 / 3, 1 / 3, 1 / 3])})
    result = a56.distances(data, "base", np.array([0, 1]), np.ones((1, 2)))
    # E_π: [1, 2], [6, 7] → μ = [3.5, 4.5]. 거리 √(0.5² + 0.5²)
    assert np.isclose(result["a5"][0], np.sqrt(0.5))
    # 1순위 수(동률 → 첫 수): [0, 1], [4, 5] vs 실제 [2, 3], [4, 5] → 성분마다 W1 = 1
    assert np.allclose(result["w1"][0], [1, 1])


def test_compare_same_model_gives_zero_and_hold():
    data = make_dump(positions=60, games=12)
    data.log_pi["R1"] = data.log_pi["base"]
    result = a56.compare(data, 0, "R1", np.ones(len(data.player), bool), n_boot=200)
    assert result["positions"] == 60 and result["games"] == 12
    for key in ("a5", "a6"):
        assert result[key]["value"] == 0 and result[key]["low"] == 0 and result[key]["high"] == 0
        assert result[key]["verdict"] == "판정 보류"


def test_compare_detects_model_closer_to_player():
    # 어댑터가 기사의 실제 수를 1순위로 두면 A5·A6 모두 베이스보다 가깝다 (통과)
    data = make_dump(positions=120, games=24)
    owner = data.owner()
    slot = np.arange(len(owner)) - data.offsets[:-1][owner]
    data.log_pi["R1"] = np.where(slot == data.target[owner], 0.0, -20.0)
    result = a56.compare(data, 1, "R1", np.ones(len(data.player), bool), n_boot=300)
    assert result["a5"]["verdict"] == "통과" and result["a6"]["verdict"] == "통과"
    assert result["a6"]["adapter"] == 0
    only_late = a56.compare(data, 1, "R1", data.ply >= 20, n_boot=50)
    assert only_late["positions"] == int(((data.player == 1) & (data.ply >= 20)).sum())


def test_compare_bootstrap_is_reproducible():
    data = make_dump()
    first = a56.compare(data, 2, "R1", np.ones(len(data.player), bool), n_boot=100)
    for key in ("a5", "a6"):
        assert first[key]["low"] < first[key]["high"]  # 대국을 다시 뽑으므로 구간에 폭이 있다
    assert first == a56.compare(data, 2, "R1", np.ones(len(data.player), bool), n_boot=100)


def test_projection_by_hand():
    data = make_dump()
    w = np.eye(3, F)
    own = data.player == 1
    result = a56.projection(data, 1, "R1", w)
    assert np.isclose(result["actual"], data.actual()[own, 1].mean())
    assert np.isclose(result["adapter"], data.expected("R1")[own, 1].mean())


def test_alpha0_files_are_not_overwritten(monkeypatch):
    import sys
    for module, args in ((a56, ["--adapters", "R4,R10,R6"]), (b6, ["--judge", "R4,R10,R6"])):
        monkeypatch.setattr(sys, "argv", ["x", *args])
        with pytest.raises(SystemExit):
            module.main()
