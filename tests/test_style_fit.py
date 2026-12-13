"""기사 지문 w_p 추정 (Task #16 단계 4)."""

import inspect
import json

import numpy as np
import pytest
import torch

from src.model.actions import MOVE_TO_ACTION
from src.style import fit
from src.style.features import FEATURES
from src.train.policy import policy_from_q

F = len(FEATURES)


def synthetic(theta, positions=20000, games=400, seed=0, low=2, high=30):
    """θ = [b, β...]인 모형에서 기사의 수를 뽑은 Sample. x[:, 0]은 실제처럼 q에서 만든 log π."""
    rng = np.random.default_rng(seed)
    counts = rng.integers(low, high + 1, positions)
    offsets = np.concatenate([[0], np.cumsum(counts)])
    q = rng.uniform(-0.1, 0.1, offsets[-1])
    x = np.column_stack([fit.log_policy(q, offsets), rng.normal(size=(offsets[-1], F))])
    logit = x @ np.asarray(theta, dtype=np.float64)
    target = np.empty(positions, np.int64)
    for i in range(positions):
        z = logit[offsets[i]:offsets[i + 1]]
        p = np.exp(z - z.max())
        target[i] = rng.choice(len(z), p=p / p.sum())
    game = np.sort(rng.integers(0, games, positions))
    ply = rng.integers(0, 80, positions)
    return fit.Sample(x, offsets, target, game, ply)


def angle(a, b):
    return np.degrees(np.arccos(np.clip(fit.cosine(np.asarray(a), np.asarray(b)), -1, 1)))


def test_log_policy_matches_training_policy():
    rng = np.random.default_rng(0)
    counts = np.array([1, 5, 3, 20])
    offsets = np.concatenate([[0], np.cumsum(counts)])
    q = rng.uniform(-1, 1, offsets[-1]).astype(np.float32)
    owner = torch.from_numpy(np.repeat(np.arange(len(counts)), counts))
    log_pi, mask = policy_from_q(torch.from_numpy(q), owner, 0.02)
    expected = log_pi[mask].double().numpy()
    assert np.allclose(fit.log_policy(q, offsets), expected, atol=1e-5)


def test_gradient_and_hessian_match_finite_differences():
    sample = synthetic([1.0, 0.3, -0.2, 0.1, 0.4], positions=300)
    weight = np.random.default_rng(1).integers(0, 4, 300).astype(float)
    theta = np.array([0.8, 0.1, 0.2, -0.3, 0.05])
    _, grad, hess = fit.objective(theta, sample, weight)
    eps = 1e-6
    for k in range(len(theta)):
        step = np.eye(len(theta))[k] * eps
        up, grad_up, _ = fit.objective(theta + step, sample, weight)
        down, grad_down, _ = fit.objective(theta - step, sample, weight)
        assert np.isclose((up - down) / (2 * eps), grad[k], atol=1e-7)
        assert np.allclose((grad_up - grad_down) / (2 * eps), hess[:, k], atol=1e-6)


def test_objective_by_hand():
    # 국면 하나, 수 2개: x = [[0, 1], [0, 0]] (F를 1로 줄인 경우). θ = [1, β], 기사는 첫 수를 둔다
    sample = fit.Sample(np.array([[0.0, 1.0], [0.0, 0.0]]), np.array([0, 2]), np.array([0]), np.array([0]),
                        np.array([30]))
    beta = 0.7
    value, grad, _ = fit.objective(np.array([1.0, beta]), sample)
    p = np.exp(beta) / (np.exp(beta) + 1)
    assert np.isclose(value, -np.log(p))
    assert np.isclose(grad[1], p - 1)


@pytest.mark.parametrize("theta, positions", [
    ([1.0, 0.5, -0.3, 0.2, 0.1], 20000),
    ([0.6, -0.1, 0.4, 0.0, -0.3], 20000),
    # b가 커서 베이스 정책이 뾰족한 경우. ‖β‖ ≈ 0.07, 2만 국면에서는 표본 오차가 커서 2°를 못 맞췄다 (11.3°)
    ([1.5, 0.3, 0.2, -0.25, 0.15], 40000),
])
def test_recovers_known_direction_within_two_degrees(theta, positions):
    sample = synthetic(theta, positions=positions)
    estimate, iterations = fit.fit(sample)
    assert iterations <= fit.MAX_ITER
    assert angle(fit.direction(estimate), fit.direction(np.array(theta))) < 2
    assert abs(estimate[0] - theta[0]) < 0.05


def test_converges_to_zero_gradient():
    sample = synthetic([1.0, 0.5, -0.3, 0.2, 0.1], positions=2000)
    estimate, _ = fit.fit(sample)
    assert np.linalg.norm(fit.objective(estimate, sample)[1]) <= fit.TOL


def test_newton_step_is_accepted_when_value_change_is_below_rounding(monkeypatch):
    # 실제 부트스트랩에서 생긴 경우: 값이 반올림 한계에서 더 줄지 않는데 기울기는 아직 1e-8보다 크다.
    # 기울기·헤시안은 2차식이고, 값은 시작점이 아니면 반올림으로 1ulp 커지는 목적 함수로 재현한다 (실측: +2.2e-16).
    # 뉴턴 단계 한 번에 최적점에 가야 한다
    optimum, hess = np.array([0.9, 0.1, -0.2, 0.3, 0.0]), np.diag([2.0, 1, 3, 1, 0.5])
    start = optimum + 3e-8

    def flat(theta, sample, weight=None):
        value = 1.0 if np.array_equal(theta, start) else np.nextafter(1.0, 2.0)
        return value, hess @ (theta - optimum), hess

    monkeypatch.setattr(fit, "objective", flat)
    sample = synthetic([1.0, 0, 0, 0, 0], positions=10)
    estimate, iterations = fit.fit(sample, theta0=start)
    assert iterations == 1 and np.allclose(estimate, optimum, atol=1e-15)


def test_player_who_follows_base_policy_has_beta_near_zero():
    sample = synthetic([1.0, 0, 0, 0, 0], positions=6000, games=200, seed=3)
    estimate, _ = fit.fit(sample)
    draws = fit.bootstrap(sample, estimate, count=100, rng=np.random.default_rng(0))
    assert abs(estimate[0] - 1) < 0.05
    assert np.abs(estimate[1:]).max() < 0.05
    low, high = np.array(fit.percentile_interval(draws[:, 1:])).T
    assert (low < 0).all() and (high > 0).all()


def test_bootstrap_is_reproducible_and_depends_on_seed():
    sample = synthetic([1.0, 0.5, -0.3, 0.2, 0.1], positions=1500, games=60)
    estimate, _ = fit.fit(sample)
    first = fit.bootstrap(sample, estimate, count=20, rng=np.random.default_rng(0))
    again = fit.bootstrap(sample, estimate, count=20, rng=np.random.default_rng(0))
    other = fit.bootstrap(sample, estimate, count=20, rng=np.random.default_rng(1))
    assert np.array_equal(first, again)
    assert not np.allclose(first, other)
    assert first.shape == (20, 1 + F)


def test_bootstrap_resamples_whole_games():
    # 대국 3개 중 하나만 β가 크다. 대국 단위 재추출이면 반복마다 그 대국의 국면이 통째로 들어가거나 빠진다
    sample = synthetic([1.0, 0.5, -0.3, 0.2, 0.1], positions=600, games=3, seed=5)
    calls = []
    original = fit.fit

    def spy(sub, weight=None, **kwargs):
        calls.append((sub.game.copy(), weight.copy()))
        return original(sub, weight, **kwargs)

    fit.fit, estimate = spy, original(sample)[0]
    try:
        fit.bootstrap(sample, estimate, count=10, rng=np.random.default_rng(0))
    finally:
        fit.fit = original
    for games, weight in calls:
        for game in np.unique(games):
            same = weight[games == game]
            assert (same == same[0]).all() and (sample.game == game).sum() == len(same)


def test_integer_weights_equal_repeating_positions():
    sample = synthetic([1.0, 0.5, -0.3, 0.2, 0.1], positions=500)
    weight = np.random.default_rng(2).integers(1, 4, 500)
    repeated = sample.select(np.repeat(np.arange(500), weight))
    assert np.allclose(fit.fit(sample, weight.astype(float))[0], fit.fit(repeated)[0], atol=1e-7)


def test_not_converging_is_an_error():
    # 기사가 항상 첫 특성이 가장 큰 수를 두면 β가 끝없이 커져 수렴하지 않는다
    sample = synthetic([1.0, 0, 0, 0, 0], positions=200)
    first = sample.x[:, 1]
    sample.target = np.array([np.argmax(first[a:b]) for a, b in zip(sample.offsets[:-1], sample.offsets[1:])])
    with pytest.raises(RuntimeError, match="수렴"):
        fit.fit(sample)


def test_select_keeps_rows_of_each_position():
    sample = synthetic([1.0, 0.5, -0.3, 0.2, 0.1], positions=50)
    index = np.array([3, 0, 3, 49])
    sub = sample.select(index)
    for k, i in enumerate(index):
        assert np.array_equal(sub.x[sub.offsets[k]:sub.offsets[k + 1]], sample.x[sample.offsets[i]:sample.offsets[i + 1]])
    assert sub.target.tolist() == sample.target[index].tolist()
    assert sample.select(np.zeros(50, bool)).num_positions == 0


def test_study_sample_uses_ply_20_and_two_or_more_moves():
    sample = synthetic([1.0, 0.5, -0.3, 0.2, 0.1], positions=400, low=1, high=3)
    study = fit.study_sample(sample)
    counts = np.diff(sample.offsets)
    assert study.num_positions == ((sample.ply >= 20) & (counts >= 2)).sum()
    assert (study.ply >= 20).all() and (np.diff(study.offsets) >= 2).all()


def test_direction_has_unit_norm_and_ignores_b():
    theta = np.array([[3.0, 3, 4, 0, 0], [0.1, 0, 0, 0, -2]])
    assert np.allclose(fit.direction(theta), [[0.6, 0.8, 0, 0], [0, 0, 0, -1]])


def test_order_gap_by_hand():
    w = {"tal": np.array([1.0, 0, 0, 0]), "karpov": np.array([1.0, 1, 0, 0]), "smyslov": np.array([0.0, 1, 0, 0])}
    # d(탈, 스미슬로프) = 1, d(탈, 카르포프) = d(카르포프, 스미슬로프) = 1 − 1/√2
    assert np.isclose(fit.order_gap(w), 1 - (1 - 1 / np.sqrt(2)))
    w["karpov"] = np.array([-1.0, 0, 0, 0])
    assert fit.order_gap(w) < 0


# --- 입력 파일 ---

MOVES = ["e2e4", "d2d4", "g1f3", "c2c4", "b1c3"]
ACTIONS = sorted(MOVE_TO_ACTION[m] for m in MOVES)
BY_ACTION = {MOVE_TO_ACTION[m]: m for m in MOVES}


def write_player(folder, player="tal", positions=40, train_only=True, **config):
    """작은 기사 폴더: q 캐시, features.npz, train.jsonl, norm.json. 국면마다 합법수 2~5개."""
    rng = np.random.default_rng(0)
    folder.mkdir(parents=True, exist_ok=True)
    counts = rng.integers(2, 6, positions)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    actions = np.concatenate([ACTIONS[:c] for c in counts]).astype(np.int16)
    q = rng.uniform(-0.2, 0.2, offsets[-1]).astype(np.float32)
    f = rng.normal(size=(offsets[-1], F)).astype(np.float32)
    targets = [int(rng.integers(0, c)) for c in counts]
    arrays_q = {"train_offsets": offsets, "train_actions": actions, "train_q": q}
    arrays_f = {"train_offsets": offsets, "train_actions": actions, "train_f": f}
    if not train_only:
        arrays_q |= {"val_offsets": np.array([0]), "val_actions": np.zeros(0, np.int16), "val_q": np.zeros(0)}
        arrays_f |= {"val_offsets": np.array([0]), "val_actions": np.zeros(0, np.int16), "val_f": np.zeros((0, F))}
    np.savez(folder / "base_q_136M.npz", **arrays_q)
    label = {"player": player, "features": list(FEATURES), "limit": None, **config}
    np.savez(folder / "features.npz", **arrays_f, config=np.array(json.dumps(label)))
    with open(folder / "train.jsonl", "w", encoding="utf-8") as out:
        for i, t in enumerate(targets):
            out.write(json.dumps({"move": BY_ACTION[ACTIONS[t]], "game_id": i // 4, "ply": i}) + "\n")
    norm_path = folder / "norm.json"
    norm_path.write_text(json.dumps({"features": list(FEATURES), "mu": [0.5, 1, -1, 0], "sigma": [2, 1, 4, 0.5]}))
    return {"offsets": offsets, "q": q, "f": f, "targets": np.array(targets), "norm": norm_path}


def test_read_train_builds_sample(tmp_path):
    made = write_player(tmp_path / "tal")
    sample, hashes = fit.read_train("tal", norm_path=made["norm"], data_dir=tmp_path / "tal")
    assert np.array_equal(sample.target, made["targets"])
    assert np.allclose(sample.x[:, 0], fit.log_policy(made["q"], made["offsets"]))
    assert np.allclose(sample.x[:, 1:], (made["f"] - [0.5, 1, -1, 0]) / [2, 1, 4, 0.5], atol=1e-6)
    assert sample.game.tolist() == [i // 4 for i in range(40)] and sample.ply.tolist() == list(range(40))
    assert set(hashes) == {"q_cache", "features", "norm", "train_jsonl"}


def test_read_train_reads_only_train(tmp_path):
    # val 배열도 val.jsonl도 없어야 읽힌다. 분할을 고르는 인자가 없다
    write_player(tmp_path / "a", train_only=True)
    write_player(tmp_path / "b", train_only=False)
    (tmp_path / "b" / "val.jsonl").write_text("이 파일을 읽으면 실패한다\n", encoding="utf-8")
    first, _ = fit.read_train("tal", norm_path=tmp_path / "a" / "norm.json", data_dir=tmp_path / "a")
    second, _ = fit.read_train("tal", norm_path=tmp_path / "b" / "norm.json", data_dir=tmp_path / "b")
    assert np.array_equal(first.x, second.x) and np.array_equal(first.target, second.target)
    assert "split" not in inspect.signature(fit.read_train).parameters
    assert not (tmp_path / "a" / "val.jsonl").exists()


def test_read_train_rejects_other_player_or_partial_file(tmp_path):
    write_player(tmp_path / "x", player="karpov")
    with pytest.raises(ValueError, match="전체 특성"):
        fit.read_train("tal", norm_path=tmp_path / "x" / "norm.json", data_dir=tmp_path / "x")
    write_player(tmp_path / "y", limit=5)
    with pytest.raises(ValueError, match="전체 특성"):
        fit.read_train("tal", norm_path=tmp_path / "y" / "norm.json", data_dir=tmp_path / "y")


def test_read_train_rejects_different_move_order(tmp_path):
    write_player(tmp_path / "tal")
    path = tmp_path / "tal" / "features.npz"
    with np.load(path) as data:
        arrays = {key: data[key] for key in data.files}
    arrays["train_actions"] = arrays["train_actions"].copy()
    arrays["train_actions"][[0, 1]] = arrays["train_actions"][[1, 0]]
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="순서"):
        fit.read_train("tal", norm_path=tmp_path / "tal" / "norm.json", data_dir=tmp_path / "tal")


def test_read_train_rejects_move_not_in_legal_list(tmp_path):
    write_player(tmp_path / "tal")
    lines = (tmp_path / "tal" / "train.jsonl").read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[0])
    record["move"] = "a2a3"
    lines[0] = json.dumps(record)
    (tmp_path / "tal" / "train.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="한 번"):
        fit.read_train("tal", norm_path=tmp_path / "tal" / "norm.json", data_dir=tmp_path / "tal")


def test_estimate_output_fields(tmp_path):
    sample = synthetic([1.0, 0.5, -0.3, 0.2, 0.1], positions=1500, games=60)
    result, draws = fit.estimate("tal", sample, {"features": "ab"}, np.random.default_rng(0), count=10)
    assert np.isclose(np.linalg.norm(result["w"]), 1)
    assert draws.shape == (10, 1 + F)
    assert result["split"] == "train" and result["bootstrap"]["count"] == 10
    assert result["sample"]["positions"] == fit.study_sample(sample).num_positions
    assert result["all_ply"]["positions"] == sample.num_positions  # 합법수 2개 이상만 있는 표본
    for low, high in result["interval"]["w"]:
        assert low <= high
