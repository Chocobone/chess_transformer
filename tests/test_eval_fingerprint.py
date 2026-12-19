"""B4·B5·B8·B9와 보조 A4·A7 (Task #19)."""

import json

import chess
import numpy as np
import pytest

from src.eval import extra, fingerprint
from src.players import PLAYERS
from src.style import fit
from src.style.b6 import StyleDump

F = 4
ADAPTERS = {"tal": "T", "karpov": "K", "smyslov": "S"}


def make(betas: dict[str, list], positions=600, games=30, seed=0) -> StyleDump:
    """모델이 exp(log π_베이스 + β · f̃)에서 뽑은 수를 1순위로 두는 합성 덤프."""
    rng = np.random.default_rng(seed)
    n, moves = positions * 3, 5
    offsets = np.arange(n + 1) * moves
    features = rng.normal(size=(n * moves, F))
    base = np.log(rng.dirichlet(np.ones(moves), n)).reshape(-1)
    log_pi = {"base": base}
    for model, beta in betas.items():
        score = (base + features @ np.asarray(beta, float)).reshape(n, moves) + rng.gumbel(size=(n, moves))
        chosen = np.eye(moves)[score.argmax(axis=1)].reshape(-1)
        log_pi[model] = np.where(chosen > 0, 0.0, -20.0)
    return StyleDump(np.repeat(np.arange(3), positions), np.tile(np.repeat(np.arange(games), positions // games), 3),
                     np.full(n, 30), offsets, rng.integers(0, moves, n), features, log_pi)


BETAS = {"T": [1.5, 0, 0, 0], "K": [1.0, 1.0, 0, 0], "S": [0, 1.5, 0, 0]}


def test_b4_recovers_fingerprints_and_order():
    data = make(BETAS)
    w = np.array([fit.direction(np.array([0, *BETAS[m]])) for m in "TKS"])
    result = fingerprint.b4_b5(data, ADAPTERS, w, True, n_boot=60)
    for p, name in enumerate(PLAYERS):
        assert np.dot(result["models"][name]["w_hat"], w[p]) > 0.98
        assert result["models"][name]["not_converged"] == 0
        assert max(result["B5"][name], key=lambda q: result["B5"][name][q]["value"]) == name
    assert result["G"]["value"] > 0 and result["B4"] == "통과"  # 카르포프가 가운데다
    held = fingerprint.b4_b5(data, ADAPTERS, w, False, n_boot=20)
    assert held["B4"] == "판정 보류" and held["G_by_interval"] == "통과"  # 데이터 전제가 깨지면 보류


def test_b4_fails_when_order_is_reversed():
    data = make({"T": BETAS["T"], "K": BETAS["S"], "S": BETAS["K"]})
    result = fingerprint.b4_b5(data, ADAPTERS, np.eye(3, F), True, n_boot=60)
    assert result["B4"] == "실패"


def test_b4_same_result_for_any_worker_count():
    data = make(BETAS, positions=150, games=10)
    one = fingerprint.b4_b5(data, ADAPTERS, np.eye(3, F), True, n_boot=12, workers=1)
    assert one == fingerprint.b4_b5(data, ADAPTERS, np.eye(3, F), True, n_boot=12, workers=3)


def test_b4_counts_refits_that_do_not_converge(monkeypatch):
    data = make(BETAS, positions=150, games=10)
    original, calls = fit.fit, []

    def sometimes(sample, weight=None, theta0=None):
        calls.append(weight is not None)
        if weight is not None and sum(calls) % 4 == 0:
            raise RuntimeError("수렴하지 않음")
        return original(sample, weight, theta0)

    monkeypatch.setattr(fit, "fit", sometimes)
    result = fingerprint.b4_b5(data, ADAPTERS, np.eye(3, F), True, n_boot=20)
    assert sum(m["not_converged"] for m in result["models"].values()) == 15 and result["G"]["low"] is not None
    monkeypatch.setattr(fit, "fit", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("발산")))
    result = fingerprint.b4_b5(data, ADAPTERS, np.eye(3, F), True, n_boot=5)
    assert result["B4"] == "판정 보류" and "추정 불가" in result["reason"]


def test_model_sample_uses_fingerprint_conditions():
    data = make(BETAS, positions=60, games=6)
    data.ply[:10] = 19
    group, weights = fingerprint.draws(data, 5)
    sample = fingerprint.model_sample(data, "T", group)
    assert sample.num_positions == 170 and weights.shape == (5, 18)
    assert all((weights[:, 6 * p:6 * p + 6].sum(axis=1) == 6).all() for p in range(3))  # 기사별 층화
    assert np.array_equal(sample.target, data.log_pi["T"].reshape(-1, 5).argmax(axis=1)[10:])


def two_moves(tal, smyslov, n=60):
    """국면마다 수 2개. tal[i], smyslov[i]는 1순위 수의 번호."""
    size = n * 3
    pick = lambda which: np.where(np.eye(2)[np.resize(which, size)] > 0, 0.0, -9.0).reshape(-1)  # noqa: E731
    return StyleDump(np.repeat(np.arange(3), n), np.tile(np.repeat(np.arange(n // 6), 6), 3), np.full(size, 30),
                     np.arange(size + 1) * 2, np.ones(size, int), np.zeros((size * 2, F)),
                     {"base": np.full(size * 2, np.log(0.5)), "T": pick(tal), "S": pick(smyslov)})


def test_b8_uses_only_positions_that_differ():
    data = two_moves([0, 1, 0], [0, 0, 0])  # 셋 중 하나만 다르고, 탈이 1번 수를 고른다
    c = np.tile([0.1, 0.4], len(data.target))
    result = fingerprint.b8(data, "T", "S", c, n_boot=200)
    assert result["positions"] == 60 and np.isclose(result["delta_c"]["value"], 0.3) and result["B8"] == "통과"
    assert np.isclose(result["actual_minus_base"]["tal"]["value"], 0.4 - 0.25)
    assert fingerprint.b8(data, "S", "T", c, n_boot=200)["B8"] == "실패"
    assert fingerprint.b8(data, "T", "T", c, n_boot=10)["B8"] == "판정 보류"


def test_raw_complexity_undoes_normalization(tmp_path):
    data = two_moves([0], [1])
    data.features[:, fingerprint.COMPLEXITY] = 2.0
    path = tmp_path / "norm.json"
    from src.style.features import FEATURES
    path.write_text(json.dumps({"features": list(FEATURES), "mu": [0.1, 5, 5, 5], "sigma": [0.2, 9, 9, 9]}))
    assert np.allclose(fingerprint.raw_complexity(data, path), 0.5)


def test_b9_orders():
    b4 = {"pairs": {"tal-karpov": {"value": 0.1}, "tal-smyslov": {"value": 0.3}, "karpov-smyslov": {"value": 0.2}}}
    out = fingerprint.b9(b4, [[0.8, 0.15, 0.05], [0.2, 0.5, 0.3], [0.05, 0.35, 0.6]])
    assert out["B4"] == ["tal-smyslov", "karpov-smyslov", "tal-karpov"]
    assert out["B6"] == ["tal-smyslov", "tal-karpov", "karpov-smyslov"]


# --- 보조 ---

def test_a4_cells():
    data = two_moves([0], [0])
    data.log_pi["base"] = np.tile([0.0, -9.0], len(data.target))  # 베이스는 늘 0번, 기사는 늘 1번 수
    data.log_pi["A"] = np.tile([[-9.0, 0.0], [0.0, -9.0]], (len(data.target) // 2, 1)).reshape(-1)
    c = np.repeat(np.arange(len(data.target)) % 2, 2).astype(float)  # 어댑터는 c가 낮은 국면에서만 맞힌다
    cells = {x["complexity"]: x for x in extra.a4(data, 0, "A", c, n_boot=50)["cells"]}
    assert cells["낮음"]["value"] == 1 and all(v["value"] == 0 for k, v in cells.items() if k != "낮음")
    assert sum(v["positions"] for v in cells.values()) == 60


def test_a7_counts_only_model_moves(tmp_path):
    folder = tmp_path / "C1_T"
    folder.mkdir()
    (folder / "config.json").write_text("{}")
    rows, text = [], ""
    for color in ("white", "black"):
        rows.append({"opening": 0, "model_color": color, "score": 0.5, "termination": "x", "ply": 5})
        text += f'[ModelColor "{color}"]\n[Result "1/2-1/2"]\n\n1. e4 d5 2. exd5 Qxd5 3. Nc3 1/2-1/2\n\n'
    (folder / "index.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (folder / "games.pgn").write_text(text)
    result = extra.a7(folder)
    assert result["games"] == 2 and result["model"]["moves"] == 5 and result["model"]["capture"] == 2 / 5


def test_move_rates_check():
    board = chess.Board("4k3/8/8/8/8/8/8/R3K3 w - - 0 1")
    out = extra.move_rates([(board, chess.Move.from_uci("a1a8")), (board, chess.Move.from_uci("a1a2"))])
    assert out == {"moves": 2, "capture": 0.0, "check": 0.5}


def test_adapters_must_be_three():
    with pytest.raises(ValueError):
        fingerprint.main(["--adapters", "R4,R10", "--out", "x.json"])
