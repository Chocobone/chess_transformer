"""스타일 항 v2: 손실, v 갱신, 학습 연결, 재개, 파일럿 정의와 대조 (Task #20)."""

import json
import math
import shutil

import numpy as np
import pytest
import torch

from gpu_train import check_run, runs
from src.data.dataset import PositionDataset, StyleInputs, cache_path, collate_fn, split_by_moves
from src.style import simulate
from src.style.features import FEATURES
from src.style.split import digest_arrays
from src.train.losses import target_style_loss, update_multiplier
from src.train.train import (TARGET_ARGS, Objective, accumulate_gradients, build_parser, chunk_loss, recorded_args,
                             sha256, target_inputs, train)
from tests.test_train import (CONFIG_KEYS_BEFORE_STYLE, MU, SIGMA, assert_same_adapter, crash_at_update, lora_model,
                              resume_after_crashes, resume_args, run_records, workspace, write_features)  # noqa: F401

GAP, CONTRAST = [0.03, -0.02, 0.05, 0.01], [0.02, -0.04, 0.01, -0.03]
V = (0.5, -1.0, 0.3, 0.8)


def write_target(path, data_dir, base_path, style_dir, **changes):
    digests = {}
    for name in ("features.npz", cache_path(data_dir, base_path).name):
        with np.load(data_dir / name) as cache:
            digests[name] = digest_arrays({key: cache[key] for key in cache.files})
    content = {"player": "tal", "features": list(FEATURES), "min_ply": 20, "min_legal_moves": 2, "base": base_path.stem,
               "temperature": 0.02, "gap": GAP, "contrast": CONTRAST,
               "sha256": {"norm": sha256(style_dir / "norm.json"), "train_jsonl": sha256(data_dir / "train.jsonl"),
                          "content": digests}, **changes}
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def setup(workspace, tmp_path_factory):  # noqa: F811
    """workspace의 국면에 ply를 붙이고 특성 캐시와 목표 파일을 더한다."""
    _, source, base = workspace
    root = tmp_path_factory.mktemp("target")
    data_dir, style_dir = root / "data", root / "style"
    shutil.copytree(source, data_dir)
    style_dir.mkdir()
    for split in ("train", "val"):
        path = data_dir / f"{split}.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        path.write_text("".join(json.dumps({**record, "ply": i % 50}) + "\n" for i, record in enumerate(records)), encoding="utf-8")
    write_features(data_dir, base)
    (style_dir / "norm.json").write_text(json.dumps({"features": list(FEATURES), "mu": MU, "sigma": SIGMA}), encoding="utf-8")
    target = write_target(style_dir / "target.json", data_dir, base, style_dir)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("src.train.train.STYLE_DIR", style_dir)
        yield root, data_dir, base, target


def style_args(setup, out, *extra, kappa="1", eta="0.5", vmax="2", target=None):
    _, data_dir, base, path = setup
    return resume_args(base, data_dir, out, "--style-target", str(target or path), "--kappa", kappa,
                       "--style-eta", eta, "--style-vmax", vmax, *extra)


def batch_of(setup, indices):
    root, data_dir, base, _ = setup
    dataset = PositionDataset(data_dir, "train", base, StyleInputs(data_dir / "features.npz", root / "style" / "norm.json", ply=True))
    return collate_fn([dataset[i] for i in indices])


# ── 손실과 v 갱신 ──────────────────────────────────

def test_loss_and_gradient_match_hand_calculation():
    """국면 4개: 쓰는 국면 2개, ply가 모자란 국면, 합법수가 하나인 국면."""
    rng = np.random.default_rng(0)
    counts, ply = [3, 4, 3, 1], torch.tensor([20, 45, 19, 30])
    z, z0, f = np.full((4, 4), -np.inf), np.full((4, 4), -np.inf), np.zeros((4, 4, 4))
    for i, n in enumerate(counts):
        z[i, :n], z0[i, :n], f[i, :n] = rng.normal(size=n), rng.normal(size=n), rng.normal(size=(n, 4))
    logits = torch.tensor(z, requires_grad=True)
    mask = torch.isfinite(logits)
    loss, shift_sum, count = target_style_loss(torch.log_softmax(logits, 1), torch.log_softmax(torch.tensor(z0), 1),
                                               torch.tensor(f), torch.tensor(V, dtype=torch.float64), mask, ply)
    loss.backward()

    expected_shift, expected_grad = np.zeros(4), np.zeros((4, 4))
    for i in (0, 1):
        n = counts[i]
        p, p0 = np.exp(z[i, :n]) / np.exp(z[i, :n]).sum(), np.exp(z0[i, :n]) / np.exp(z0[i, :n]).sum()
        expected_shift += (p - p0) @ f[i, :n]
        score = f[i, :n] @ np.array(V)
        expected_grad[i, :n] = -p * (score - p @ score) / 4  # 배치의 국면 수 4로 나눈다
    assert count == 2 and np.allclose(shift_sum.numpy(), expected_shift) and not shift_sum.requires_grad
    assert loss.item() == pytest.approx(-(expected_shift @ np.array(V)) / 4)
    assert np.allclose(logits.grad.numpy(), expected_grad)  # ply 20 미만과 합법수 1개 국면은 0이다


def test_gradient_step_moves_toward_v():
    """손실을 줄이면 v 방향의 이동량이 커진다 (부호 확인)."""
    f = torch.tensor([[[1.0, 0, 0, 0], [0, 0, 0, 0]]])
    logits = torch.zeros(1, 2, requires_grad=True)
    mask, ply, v = torch.ones(1, 2, dtype=torch.bool), torch.tensor([30]), torch.tensor([1.0, 0, 0, 0])
    target_style_loss(torch.log_softmax(logits, 1), torch.log_softmax(torch.zeros(1, 2), 1), f, v, mask, ply)[0].backward()
    assert logits.grad[0, 0] < 0 < logits.grad[0, 1]


def test_multiplier_update():
    v, capped = update_multiplier((0.1, 0.0), (0.05, -0.02), (0.2, 0.1), count=10, positions=32, eta=0.5, vmax=1.0)
    assert not capped and np.allclose(v, [0.1 + 0.5 * 10 / 32 * (0.05 - 0.02), 0.5 * 10 / 32 * (-0.02 - 0.01)])
    # 쓸 국면이 없는 배치에서는 그대로다
    assert update_multiplier((0.1, 0.2), (1.0, 1.0), (0.0, 0.0), 0, 32, 0.5, 1.0) == ((0.1, 0.2), False)
    v, capped = update_multiplier((0.9, 0.0), (10.0, 10.0), (0.0, 0.0), 32, 32, 1.0, 1.0)
    assert capped and math.hypot(*v) == pytest.approx(1.0) and v[0] / v[1] == pytest.approx(10.9 / 10.0)


def test_multiplier_matches_simulation():
    """η를 고른 모의실험과 학습이 같은 식을 쓴다."""
    rng = np.random.default_rng(3)
    for vmax in (0.2, 5.0):
        v, goal, mean, count = rng.normal(size=4), rng.normal(size=4), rng.normal(size=4), 23
        ours = update_multiplier(tuple(v), tuple(goal), tuple(mean * count), count, 32, 0.3, vmax)[0]
        assert np.allclose(ours, simulate.update_v(v, mean, count / 32, goal, 0.3, vmax))


@pytest.mark.parametrize("start", [0.0, 3.0])
def test_converges_to_target_from_below_and_above(start):
    """모방 항 없이 국면 하나의 로짓을 움직이면 목표에서 멈춘다. 목표를 넘은 곳에서 시작해도 되돌아온다."""
    f = torch.tensor([[[1.0], [0.0], [-0.5]]], dtype=torch.float64)
    base = torch.log_softmax(torch.zeros(1, 3, dtype=torch.float64), 1)
    logits = torch.tensor([[start, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    mask, ply, v, goal = torch.ones(1, 3, dtype=torch.bool), torch.tensor([30]), (0.0,), (0.2,)
    shifts = []
    for _ in range(3000):
        logits.grad = None
        loss, shift, count = target_style_loss(torch.log_softmax(logits, 1), base, f, torch.tensor(v, dtype=torch.float64), mask, ply)
        # 모방 항 대신 시작점으로 당기는 약한 힘
        (loss + 0.05 * logits.square().sum()).backward()
        with torch.no_grad():
            logits -= 0.3 * logits.grad
        v, _ = update_multiplier(v, goal, shift.tolist(), count, 1, 0.1, 10.0)
        shifts.append(shift.item())
    assert abs(shifts[0] - 0.2) > 0.1 and shifts[-1] == pytest.approx(0.2, abs=1e-3)


# ── 배치와 기울기 누적 ────────────────────────────────

def test_batch_carries_ply(setup):
    batch = batch_of(setup, [3, 25, 49, 60])
    assert batch.ply.tolist() == [3, 25, 49, 10]
    chunks = split_by_moves(batch, 1)
    assert len(chunks) == 4 and torch.cat([chunk.ply for chunk in chunks]).tolist() == batch.ply.tolist()
    assert chunks[1].to("cpu").ply.tolist() == [25]


def test_accumulated_gradient_equals_single_pass(setup):
    _, _, base, _ = setup
    batch = batch_of(setup, range(12, 36))
    objective = Objective(tau=0.0, v=V)
    model, parameters = lora_model(base)
    single = accumulate_gradients(model, batch, objective, max_moves=10_000)
    expected = [parameter.grad.clone() for parameter in parameters]
    assert single["shift_count"] == 16 and single["style"] != 0
    for max_moves in (1, 64):
        model.zero_grad()
        totals = accumulate_gradients(model, batch, objective, max_moves=max_moves)
        for parameter, grad in zip(parameters, expected):
            assert torch.allclose(parameter.grad, grad, atol=1e-4 * (grad.abs().max().item() + 1e-12), rtol=1e-4)
        assert totals["shift_count"] == 16 and np.allclose(totals["shift_sum"], single["shift_sum"], atol=1e-4)
        assert totals["loss"] == pytest.approx(single["loss"], rel=1e-4)


def test_opening_only_batch_has_no_style_term(setup):
    """ply 20 이상 국면이 없으면 α = 0과 손실·기울기가 같다."""
    _, _, base, _ = setup
    batch = batch_of(setup, range(0, 16))
    model, parameters = lora_model(base)
    results = []
    for objective in (Objective(), Objective(v=V)):
        model.zero_grad()
        totals = accumulate_gradients(model, batch, objective, max_moves=64)
        results.append((totals["loss"], [parameter.grad.clone() for parameter in parameters]))
    assert totals["shift_count"] == 0 and totals["shift_sum"] == [0.0] * 4
    assert results[0][0] == results[1][0] and all(torch.equal(a, b) for a, b in zip(results[0][1], results[1][1]))


def test_chunk_loss_rejects_wrong_use(setup):
    batch = batch_of(setup, range(20, 24))
    q = torch.rand(batch.num_moves)
    with pytest.raises(ValueError, match="alpha"):
        chunk_loss(q, batch, Objective(alpha=0.5, w_p=V, v=V))
    batch.ply = None
    with pytest.raises(ValueError, match="ply"):
        chunk_loss(q, batch, Objective(v=V))


# ── 학습 ────────────────────────────────────────

@pytest.fixture(scope="module")
def reference(setup):
    out = setup[0] / "reference"
    train(style_args(setup, out))
    return out


def test_training_records_v_shift_and_config(setup, reference):
    records = run_records(reference)
    (first,) = [r for r in records if r["type"] == "style_start"]
    steps = [r for r in records if r["type"] == "train"]
    assert first["step"] == 1 and np.allclose(first["shift"], 0, atol=1e-5)  # LoRA 효과가 0이다
    assert steps[0]["style"] == 0 and any(r["style"] != 0 for r in steps[1:])
    goal = np.array(GAP) + np.array(CONTRAST)
    v = np.zeros(4)
    for r in steps:  # 기록된 이동량으로 v를 다시 만든다 (기록 간격 1, 배치는 16개와 마지막 8개)
        v = simulate.update_v(v, np.array(r["style_shift"]), r["style_positions"] / (8 if r["step"] % 8 == 0 else 16), goal, 0.5, 2.0)
        assert np.allclose(v, r["style_v"]) and r["style_updates"] == 1
    config = json.loads((reference / "config.json").read_text(encoding="utf-8"))
    assert set(config) == CONFIG_KEYS_BEFORE_STYLE | set(TARGET_ARGS) | {"style_sha256", "style_goal"}
    assert np.allclose(config["style_goal"], goal)
    assert set(config["style_sha256"]) == {"norm", "train_jsonl", "features.npz", cache_path(setup[1], setup[2]).name, "target"}


@pytest.mark.parametrize("crashes", [[6], [5, 9, 14]])
def test_resume_matches_uninterrupted(setup, reference, tmp_path, monkeypatch, crashes):
    _, data_dir, base, target = setup
    out = tmp_path / "run"
    options = ("--style-target", str(target), "--kappa", "1", "--style-eta", "0.5", "--style-vmax", "2")
    resume_after_crashes(base, data_dir, out, monkeypatch, crashes, *options)
    assert run_records(out) == run_records(reference)
    assert_same_adapter(reference, out)


def test_window_survives_resume_between_records(setup, reference, tmp_path, monkeypatch):
    """기록 사이(체크포인트 3, 기록 5)에서 이어도 모든 갱신의 이동량이 기록에 들어간다."""
    _, data_dir, base, target = setup
    options = ("--style-target", str(target), "--kappa", "1", "--style-eta", "0.5", "--style-vmax", "2", "--log-every", "5")
    out = tmp_path / "run"
    resume_after_crashes(base, data_dir, out, monkeypatch, [5, 8], *options)
    every = [r for r in run_records(reference) if r["type"] == "train"]
    records = [r for r in run_records(out) if r["type"] == "train"]
    assert [(r["step"], r["style_updates"]) for r in records] == [(5, 5), (10, 5), (15, 5), (16, 1)]
    part = every[:5]
    count = sum(r["style_positions"] for r in part)
    expected = sum(np.array(r["style_shift"]) * r["style_positions"] for r in part) / count
    assert records[0]["style_positions"] == count and np.allclose(records[0]["style_shift"], expected)


def test_cap_is_counted_and_respected(setup, tmp_path):
    train(style_args(setup, tmp_path / "run", "--max-steps", "6", eta="50", vmax="0.1"))
    records = [r for r in run_records(tmp_path / "run") if r["type"] == "train"]
    assert any(r["style_capped"] for r in records)
    assert all(math.hypot(*r["style_v"]) <= 0.1 * (1 + 1e-9) for r in records)


def test_resume_rejects_changed_target(setup, tmp_path, monkeypatch):
    root, data_dir, base, _ = setup
    target = write_target(tmp_path / "t.json", data_dir, base, root / "style")
    out = tmp_path / "run"
    crash_at_update(monkeypatch, 5)
    with pytest.raises(RuntimeError, match="중단"):
        train(style_args(setup, out, target=target))
    monkeypatch.setattr("src.train.train.accumulate_gradients", accumulate_gradients)
    write_target(target, data_dir, base, root / "style", gap=[0.1, 0, 0, 0])
    with pytest.raises(ValueError, match="style_goal.*style_sha256"):
        train(style_args(setup, out, "--resume", target=target))
    with pytest.raises(ValueError, match="style_eta"):
        train(style_args(setup, out, "--resume", target=target, eta="0.4"))
    with pytest.raises(ValueError, match="kappa"):
        train(resume_args(base, data_dir, out, "--resume"))


def test_wrong_options_fail_before_start(setup, tmp_path):
    _, data_dir, base, target = setup
    out = tmp_path / "run"
    with pytest.raises(ValueError, match="함께 쓸 수 없다"):
        train(style_args(setup, out, "--alpha", "0.5"))
    with pytest.raises(ValueError, match="함께만"):
        train(resume_args(base, data_dir, out, "--kappa", "1"))
    with pytest.raises(ValueError, match="style_eta"):
        train(resume_args(base, data_dir, out, "--style-target", str(target), "--kappa", "1"))
    with pytest.raises(ValueError, match="0보다"):
        train(style_args(setup, out, eta="0"))
    assert not out.exists()


def test_target_must_match_player_and_data(setup, tmp_path):
    root, data_dir, base, _ = setup
    style_dir = root / "style"

    def load(path, folder=data_dir):
        return target_inputs(style_args(setup, tmp_path / "x", target=path), folder, style_dir)

    assert np.allclose(load(write_target(tmp_path / "ok.json", data_dir, base, style_dir))[1], np.add(GAP, CONTRAST))
    for key, value in (("player", "karpov"), ("min_ply", 10), ("base", "270M"), ("temperature", 0.03)):
        with pytest.raises(ValueError, match=key):
            load(write_target(tmp_path / "bad.json", data_dir, base, style_dir, **{key: value}))
    copy = tmp_path / "data"
    shutil.copytree(data_dir, copy)
    target = write_target(tmp_path / "copy.json", data_dir, base, style_dir)
    load(target, copy)
    write_features(copy, base, seed=1)
    with pytest.raises(ValueError, match="features.npz"):
        load(target, copy)


def test_old_training_records_no_new_arguments():
    plain = recorded_args(build_parser().parse_args(["--player", "tal", "--base", "b", "--out", "o"]))
    assert not set(TARGET_ARGS) & set(plain)


# ── 파일럿 정의와 대조 ──────────────────────────────────

PILOTS = {"P1": ("tal", None), "P2": ("smyslov", None), "P3": ("tal", 0.0), "P4": ("smyslov", 0.0),
          "P5": ("tal", 1.0), "P6": ("smyslov", 1.0)}


@pytest.mark.parametrize("run_id", PILOTS)
def test_pilot_definitions(run_id):
    """1 epoch, 새 분할, 스타일 항 v2 말고는 R1·R2와 같다."""
    player, kappa = PILOTS[run_id]
    pilot = vars(build_parser().parse_args(runs.train_args(run_id)[4:]))
    pair = vars(build_parser().parse_args(runs.train_args("R1" if player == "tal" else "R2")[4:]))
    changed = {key for key in pair if pilot[key] != pair[key]}
    assert changed == {"epochs", "out", "data_dir"} | (set() if kappa is None else set(TARGET_ARGS))
    assert pilot["epochs"] == 1 and pilot["data_dir"].as_posix() == f"data/split20/{player}" and pilot["alpha"] == 0
    if kappa is not None:
        assert pilot["style_target"].as_posix() == f"style/target20_{player}.json"
        assert (pilot["kappa"], pilot["style_eta"], pilot["style_vmax"]) == (kappa, 0.003, runs.A1)


def test_smoke_target_is_like_p5():
    smoke, p5 = (vars(build_parser().parse_args(runs.train_args(run_id)[4:])) for run_id in ("smoke_target", "P5"))
    assert {key for key in p5 if smoke[key] != p5[key]} == {"out", "max_steps", "eval_every", "eval_positions"}


def write_run(folder, run_id, steps=(20, 40, 60), **config_changes):
    """학습 정의대로 만든 가짜 학습 폴더. 목표와 분할은 저장소의 style/을 쓴다."""
    run = runs.get_run(run_id)
    positions = json.loads((check_run.REPO / "style" / "split20.json").read_text(encoding="utf-8"))["players"][run.player]["positions"]
    config = check_run.expected_config(run_id)
    config |= {"total_steps": steps[-1], "device": "cuda", "warmup_steps": check_run.effective_warmup(200, steps[-1]),
               "train_positions": positions["train"], "val_positions": config["eval_positions"] or positions["dev"]}
    records = [{"type": "baseline"}]
    if run.kappa is not None:
        hashes, goal = check_run.expected_target(run.player, run.kappa, check_run.REPO / "style")
        config |= {"style_sha256": hashes, "style_goal": goal}
        records.append({"type": "style_start", "step": 1, "shift": [0.0] * 4})
    previous = 0
    for step in steps:
        record = {"type": "train", "step": step, "loss": 1.0, "imitation": 1.2, "style": 0.0, "strength": 0.005, "grad_norm": 0.5}
        if run.kappa is not None:
            record |= {"style": -0.01, "style_v": [0.1, 0, 0, 0], "style_shift": [0.01] * 4, "style_updates": step - previous}
        records.append(record)
        previous = step
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(config | config_changes), encoding="utf-8")
    (folder / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    (folder / "DONE").write_text("끝\n", encoding="utf-8")
    return folder


@pytest.mark.parametrize("run_id", [*PILOTS, "smoke_target"])
def test_check_run_accepts_pilots(tmp_path, run_id):
    assert check_run.check(run_id, write_run(tmp_path / run_id, run_id))[0] == []


@pytest.mark.parametrize("change, message", [
    ({"kappa": 0.0}, "kappa"), ({"style_eta": 0.01}, "style_eta"), ({"style_goal": [0, 0, 0, 0]}, "style_goal"),
    ({"style_sha256": {}}, "style_sha256"), ({"train_positions": 75000}, "train_positions"), ({"w_p": [1]}, "w_p")])
def test_check_run_rejects_changed_pilot(tmp_path, change, message):
    problems = check_run.check("P5", write_run(tmp_path / "P5", "P5", **change))[0]
    assert problems and all(message in problem for problem in problems)


def test_check_run_rejects_bad_style_records(tmp_path):
    folder = write_run(tmp_path / "P5", "P5")
    records = [json.loads(line) for line in (folder / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    records[2]["style_v"] = [3.0, 0, 0, 0]
    records[3]["style_updates"] = 12
    del records[4]["style_shift"], records[1]
    (folder / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    problems = "\n".join(check_run.check("P5", folder)[0])
    for text in ("style_start", "갱신 20: v의 길이", "갱신 40: 이동량을 모은", "갱신 60: style_v나"):
        assert text in problems
