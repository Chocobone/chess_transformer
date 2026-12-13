import json
import math
import random

import chess
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from scripts.cache_base_q import build_cache, compute_base_q
from src.data.dataset import Batch, PositionDataset, cache_path, collate_fn, split_by_moves
from src.model.lora import LoRALinear, inject_lora, load_adapter, lora_state_dict
from src.model.transformer import ActionValueTransformer, TransformerConfig, load_base, save_base
from src.train.policy import legal_action_tokens
from src.train.train import Objective, accumulate_gradients, build_parser, evaluate, lr_factor, train

TINY = TransformerConfig(embedding_dim=32, num_layers=2, num_heads=4)


def random_records(count: int, seed: int) -> list[dict]:
    """무작위 대국에서 뽑은 (국면, 둔 수). 전처리 출력 중 학습이 쓰는 필드만 채운다."""
    rng = random.Random(seed)
    records, board = [], chess.Board()
    while len(records) < count:
        if board.is_game_over() or board.fullmove_number > 40:
            board = chess.Board()
        move = rng.choice(list(board.legal_moves))
        records.append({"fen": board.fen(), "move": move.uci()})
        board.push(move)
    return records


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    """소형 무작위 베이스, 국면 데이터, q 캐시가 들어 있는 폴더."""
    root = tmp_path_factory.mktemp("train")
    data_dir = root / "data"
    data_dir.mkdir()
    for split, count, seed in (("train", 120, 1), ("val", 40, 2)):
        with open(data_dir / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for record in random_records(count, seed):
                f.write(json.dumps(record) + "\n")
    torch.manual_seed(0)
    base = root / "tiny.pt"
    save_base(ActionValueTransformer(TINY), base)
    build_cache(load_base(base).eval(), data_dir, base, batch_moves=200)
    return root, data_dir, base


def load_batch(data_dir, base, split="train", count=16) -> Batch:
    dataset = PositionDataset(data_dir, split, base)
    return collate_fn([dataset[i] for i in range(count)])


def test_cache_matches_policy_order_and_model(workspace):
    _, data_dir, base = workspace
    dataset = PositionDataset(data_dir, "val", base)
    assert len(dataset) == 40
    tokens, owner, action_ids = legal_action_tokens(dataset.fens)
    assert np.array_equal(dataset.actions, action_ids.numpy())
    assert np.array_equal(np.diff(dataset.offsets), torch.bincount(owner).numpy())
    with torch.no_grad():
        expected = load_base(base).eval().win_prob(tokens)
    assert np.allclose(dataset.q, expected.numpy(), atol=1e-5)


def test_compute_base_q_is_independent_of_batch_size(workspace):
    _, data_dir, base = workspace
    model = load_base(base).eval()
    fens = PositionDataset(data_dir, "val", base).fens
    small = compute_base_q(model, fens, batch_moves=1)  # 국면 하나씩
    large = compute_base_q(model, fens, batch_moves=10_000)
    assert np.array_equal(small[0], large[0]) and np.array_equal(small[1], large[1])
    assert np.allclose(small[2], large[2], atol=1e-5)


def test_collate(workspace):
    _, data_dir, base = workspace
    dataset = PositionDataset(data_dir, "train", base)
    batch = collate_fn([dataset[i] for i in range(8)])
    counts = [chess.Board(fen).legal_moves.count() for fen in dataset.fens[:8]]
    assert batch.num_positions == 8 and batch.num_moves == sum(counts)
    assert batch.tokens.shape == (sum(counts), 79)
    assert torch.bincount(batch.owner).tolist() == counts
    # target_idx가 가리키는 줄의 행동 토큰이 기사가 둔 수다
    starts = np.concatenate([[0], np.cumsum(counts)])[:-1]
    chosen = batch.tokens[torch.from_numpy(starts) + batch.target_idx, -2]
    assert chosen.tolist() == dataset.targets[:8].tolist()
    assert np.array_equal(batch.q_base.numpy(), dataset.q[: sum(counts)])


def test_dataset_rejects_stale_cache(workspace, tmp_path):
    _, data_dir, base = workspace
    for name in ("train.jsonl", "val.jsonl"):
        (tmp_path / name).write_text((data_dir / name).read_text())
    with pytest.raises(FileNotFoundError):
        PositionDataset(tmp_path, "train", base)

    with np.load(cache_path(data_dir, base)) as cache:
        arrays = dict(cache)
    # 수 순서가 뒤바뀐 캐시
    tampered = dict(arrays)
    tampered["train_actions"] = arrays["train_actions"][::-1].copy()
    np.savez(cache_path(tmp_path, base), **tampered)
    dataset = PositionDataset(tmp_path, "train", base)
    with pytest.raises(ValueError):
        collate_fn([dataset[0], dataset[1]])
    # 국면 수가 다른 캐시
    tampered = dict(arrays)
    tampered["train_offsets"] = arrays["train_offsets"][:-1]
    np.savez(cache_path(tmp_path, base), **tampered)
    with pytest.raises(ValueError):
        PositionDataset(tmp_path, "train", base)


@pytest.mark.parametrize("max_moves", [1, 30, 64, 128, 10_000])
def test_split_by_moves(workspace, max_moves):
    _, data_dir, base = workspace
    batch = load_batch(data_dir, base)
    counts = torch.bincount(batch.owner).tolist()
    chunks = split_by_moves(batch, max_moves)

    # 이어 붙이면 원래 배치가 된다: 순서와 총 개수 보존, 국면은 쪼개지지 않는다
    assert sum(chunk.num_positions for chunk in chunks) == batch.num_positions
    assert torch.equal(torch.cat([chunk.tokens for chunk in chunks]), batch.tokens)
    assert torch.equal(torch.cat([chunk.q_base for chunk in chunks]), batch.q_base)
    assert torch.equal(torch.cat([chunk.target_idx for chunk in chunks]), batch.target_idx)
    assert [n for chunk in chunks for n in torch.bincount(chunk.owner).tolist()] == counts

    for chunk in chunks:
        assert chunk.owner[0] == 0 and chunk.owner[-1] == chunk.num_positions - 1
        # 한도 이하이거나, 한도보다 큰 국면 하나만 든 묶음이다
        assert chunk.num_moves <= max_moves or chunk.num_positions == 1
    if max_moves == 1:
        assert len(chunks) == batch.num_positions
    if max_moves == 10_000:
        assert len(chunks) == 1


def lora_model(base, seed: int = 0):
    model = load_base(base)
    parameters = inject_lora(model, rank=4, alpha=8)
    # B가 0이면 A의 기울기가 0이라 비교가 약해지므로 B를 채운다
    torch.manual_seed(seed)
    for module in model.modules():
        if isinstance(module, LoRALinear):
            torch.nn.init.normal_(module.lora_B, std=0.05)
    return model, parameters


@pytest.mark.parametrize("gamma", [0.0, 1.0])
def test_accumulated_gradient_equals_single_pass(workspace, gamma):
    _, data_dir, base = workspace
    batch = load_batch(data_dir, base, count=24)
    objective = Objective(temperature=0.02, tau=0.0, lam=1.0, gamma=gamma)

    model, parameters = lora_model(base)
    single = accumulate_gradients(model, batch, objective, max_moves=10_000)
    expected = [parameter.grad.clone() for parameter in parameters]
    assert any(grad.abs().max() > 0 for grad in expected)

    for max_moves in (1, 64, 128):
        model.zero_grad()
        totals = accumulate_gradients(model, batch, objective, max_moves=max_moves)
        assert len(split_by_moves(batch, max_moves)) > 1
        for parameter, grad in zip(parameters, expected):
            scale = grad.abs().max().item() + 1e-12
            assert torch.allclose(parameter.grad, grad, atol=1e-4 * scale, rtol=1e-4)
        for name, value in single.items():
            assert totals[name] == pytest.approx(value, rel=1e-4, abs=1e-6)


def test_update_is_independent_of_chunk_size(workspace):
    _, data_dir, base = workspace
    batch = load_batch(data_dir, base, count=24)
    objective = Objective()
    adapters = []
    for max_moves in (10_000, 48):
        model, parameters = lora_model(base)
        optimizer = torch.optim.SGD(parameters, lr=0.1)
        accumulate_gradients(model, batch, objective, max_moves=max_moves)
        optimizer.step()
        adapters.append(lora_state_dict(model))
    for key, value in adapters[0].items():
        assert torch.allclose(adapters[1][key], value, atol=1e-6), key


def test_evaluate_hand_calculation():
    # 국면 1개, 수 2개. 베이스 q = [0.6, 0.5], T = 0.1 → π = [σ(1), 1 − σ(1)]. 기사는 둘째 수를 뒀다.
    batch = Batch(
        tokens=torch.zeros(2, 79, dtype=torch.long),
        owner=torch.tensor([0, 0]),
        q_base=torch.tensor([0.6, 0.5]),
        target_idx=torch.tensor([1]),
    )
    metrics = evaluate(None, [batch], Objective(temperature=0.1, tau=0.05), max_moves=1024)
    second = 1 - 1 / (1 + math.exp(-1.0))
    assert metrics["imitation"] == pytest.approx(-math.log(second), abs=1e-5)
    assert metrics["top1"] == 0.0 and metrics["top3"] == 1.0
    assert metrics["regret"] == pytest.approx(second * 0.1, abs=1e-6)
    assert metrics["regret_top1"] == pytest.approx(0.0, abs=1e-7)
    assert metrics["band_violation"] == pytest.approx(second, abs=1e-6)
    assert metrics["strength"] == pytest.approx(second * 0.05, abs=1e-6)


def test_untrained_adapter_matches_baseline(workspace):
    _, data_dir, base = workspace
    loader = DataLoader(PositionDataset(data_dir, "val", base), batch_size=16, collate_fn=collate_fn)
    objective = Objective()
    baseline = evaluate(None, loader, objective, max_moves=1024)
    model = load_base(base)
    inject_lora(model, rank=4)
    model.train()
    metrics = evaluate(model, loader, objective, max_moves=100)
    assert model.training  # 평가 뒤 학습 모드로 돌아온다
    for name, value in baseline.items():
        assert metrics[name] == pytest.approx(value, rel=1e-3, abs=1e-5), name


def test_lr_factor():
    assert lr_factor(0, 10, 100) == pytest.approx(0.1)
    assert lr_factor(9, 10, 100) == pytest.approx(1.0)
    assert lr_factor(10, 10, 100) == pytest.approx(1.0)
    assert lr_factor(55, 10, 100) == pytest.approx(0.5)
    assert lr_factor(100, 10, 100) == pytest.approx(0.0, abs=1e-12)


def test_training_smoke(workspace):
    """캐시 → 학습 몇 스텝 → 어댑터 저장 → 새 베이스에 재로드까지 CPU에서 완주한다."""
    root, data_dir, base = workspace
    out = root / "run"
    args = build_parser().parse_args([
        "--player", "tal", "--base", str(base), "--out", str(out), "--data-dir", str(data_dir),
        "--rank", "4", "--lora-alpha", "8", "--lr", "1e-2", "--epochs", "2", "--batch-positions", "16",
        "--max-moves-per-forward", "64", "--max-steps", "6", "--log-every", "2", "--eval-every", "3",
        "--device", "cpu", "--num-workers", "0",
    ])
    final = train(args)

    records = [json.loads(line) for line in open(out / "log.jsonl", encoding="utf-8")]
    assert records[0]["type"] == "baseline"
    assert [r["step"] for r in records if r["type"] == "train"] == [2, 4, 6]
    assert [r["step"] for r in records if r["type"] == "eval"] == [3, 6]
    assert all(math.isfinite(r["loss"]) for r in records if r["type"] == "train")
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["total_steps"] == 6 and config["trainable_parameters"] == 2 * 4 * 2 * 4 * 32

    # 어댑터만 저장된다
    checkpoint = torch.load(out / "adapter.pt", weights_only=True)
    assert all(key.endswith(("lora_A", "lora_B")) for key in checkpoint["state_dict"])

    # 새 베이스에 실으면 학습 직후와 같은 지표가 나오고, 베이스 기준선과는 다르다
    model = load_base(base)
    settings = load_adapter(model, out / "adapter.pt")
    assert settings == {"rank": 4, "alpha": 8.0, "dropout": 0.0, "targets": ["q", "k", "v", "o"]}
    loader = DataLoader(PositionDataset(data_dir, "val", base), batch_size=16, collate_fn=collate_fn)
    reloaded = evaluate(model.eval(), loader, Objective(), max_moves=1024)
    for name, value in final.items():
        assert reloaded[name] == pytest.approx(value, rel=1e-4, abs=1e-6), name
    assert reloaded["imitation"] != pytest.approx(records[0]["imitation"], abs=1e-6)


def resume_args(base, data_dir, out, *extra: str):
    """epoch당 8 갱신(국면 120개, 16개씩), 2 epoch로 16 갱신. 평가는 4, 체크포인트는 3 갱신마다."""
    return build_parser().parse_args([
        "--player", "tal", "--base", str(base), "--out", str(out), "--data-dir", str(data_dir),
        "--rank", "4", "--lora-alpha", "8", "--lr", "1e-2", "--epochs", "2", "--batch-positions", "16",
        "--max-moves-per-forward", "64", "--log-every", "1", "--eval-every", "4", "--checkpoint-every", "3",
        "--warmup-steps", "1", "--device", "cpu", "--num-workers", "0", *extra,
    ])


def run_records(out) -> list[dict]:
    """log.jsonl에서 실행마다 달라지는 값(시간)과 재개 표시를 뺀 기록."""
    records = [json.loads(line) for line in open(out / "log.jsonl", encoding="utf-8")]
    return [
        {key: value for key, value in record.items() if key not in ("positions_per_sec", "elapsed")}
        for record in records if record["type"] != "resume"
    ]


def crash_at_update(monkeypatch, update: int) -> None:
    """이 실행의 update번째 갱신에서 학습이 죽게 한다."""
    calls = {"count": 0}

    def crashing(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == update:
            raise RuntimeError("중단")
        return accumulate_gradients(*args, **kwargs)

    monkeypatch.setattr("src.train.train.accumulate_gradients", crashing)


@pytest.fixture(scope="module")
def uninterrupted(workspace):
    """끊기지 않고 끝까지 돈 학습."""
    root, data_dir, base = workspace
    out = root / "resume_reference"
    train(resume_args(base, data_dir, out))
    return out


# 죽는 시점(전체 기준 갱신 번호)과 그때 남아 있는 마지막 체크포인트:
# 6 → 4 (평가 직후), 8 → 6 (epoch 중간), 9 → 8 (epoch 경계), 12 → 9 (둘째 epoch 중간), 16 → 15 (마지막 갱신 직전)
def resume_after_crashes(base, data_dir, out, monkeypatch, crashes, *extra: str) -> dict:
    """crashes의 갱신 번호(전체 기준)마다 죽였다가 --resume으로 끝까지 돈다."""
    done = 0
    for crash in crashes:
        crash_at_update(monkeypatch, crash - done)
        with pytest.raises(RuntimeError, match="중단"):
            train(resume_args(base, data_dir, out, "--resume", *extra))
        done = torch.load(out / "checkpoint.pt", weights_only=True)["step"] if (out / "checkpoint.pt").exists() else 0
    monkeypatch.undo()
    return train(resume_args(base, data_dir, out, "--resume", *extra))


def assert_same_adapter(reference_out, out) -> None:
    reference = torch.load(reference_out / "adapter.pt", weights_only=True)["state_dict"]
    other = torch.load(out / "adapter.pt", weights_only=True)["state_dict"]
    assert reference.keys() == other.keys()
    assert all(torch.equal(reference[key], other[key]) for key in reference)


@pytest.mark.parametrize("crashes", [[6], [8], [9], [12], [16], [2], [6, 12], [5, 8, 9, 14]])
def test_resume_matches_uninterrupted(workspace, uninterrupted, tmp_path, monkeypatch, crashes):
    root, data_dir, base = workspace
    out = tmp_path / "run"
    final = resume_after_crashes(base, data_dir, out, monkeypatch, crashes)

    expected = run_records(uninterrupted)
    assert run_records(out) == expected
    assert final == {key: value for key, value in expected[-1].items() if key not in ("type", "step")}
    assert_same_adapter(uninterrupted, out)
    # config.json은 재개할 때 다시 쓰지 않는다
    assert json.loads((out / "config.json").read_text(encoding="utf-8"))["total_steps"] == 16


def test_num_workers_does_not_change_result(workspace, uninterrupted, tmp_path):
    """worker를 쓰면 반복자를 epoch마다 새로 만들지 않는다. 그래도 순서와 결과는 같아야 한다."""
    root, data_dir, base = workspace
    out = tmp_path / "run"
    train(resume_args(base, data_dir, out, "--num-workers", "2"))
    assert run_records(out) == run_records(uninterrupted)
    assert_same_adapter(uninterrupted, out)


# worker를 쓸 때 epoch 경계 뒤에서 재개: 9 → 8 (epoch 경계), 12 → 9 (둘째 epoch 중간)
@pytest.mark.parametrize("crashes", [[9], [12], [6, 12]])
def test_resume_with_workers_matches_uninterrupted(workspace, uninterrupted, tmp_path, monkeypatch, crashes):
    root, data_dir, base = workspace
    out = tmp_path / "run"
    resume_after_crashes(base, data_dir, out, monkeypatch, crashes, "--num-workers", "2")
    assert run_records(out) == run_records(uninterrupted)
    assert_same_adapter(uninterrupted, out)


def test_resume_rejects_checkpoint_of_old_data_order(workspace, uninterrupted, tmp_path, monkeypatch):
    """데이터 순서 방식 표시가 없는 (수정 전) 체크포인트로는 끝나지 않은 학습을 잇지 않는다."""
    root, data_dir, base = workspace
    out = tmp_path / "run"
    crash_at_update(monkeypatch, 5)
    with pytest.raises(RuntimeError, match="중단"):
        train(resume_args(base, data_dir, out, "--resume"))
    monkeypatch.undo()
    state = torch.load(out / "checkpoint.pt", weights_only=True)
    del state["data_order"]
    torch.save(state, out / "checkpoint.pt")
    with pytest.raises(ValueError, match="데이터 순서"):
        train(resume_args(base, data_dir, out, "--resume"))

    # 이미 끝난 학습은 표시가 없어도 갱신 없이 끝난다
    finished = tmp_path / "finished"
    train(resume_args(base, data_dir, finished))
    state = torch.load(finished / "checkpoint.pt", weights_only=True)
    del state["data_order"]
    torch.save(state, finished / "checkpoint.pt")
    train(resume_args(base, data_dir, finished, "--resume"))
    assert run_records(finished) == run_records(uninterrupted)


def test_resume_of_finished_run_does_nothing(workspace, uninterrupted, tmp_path):
    root, data_dir, base = workspace
    out = tmp_path / "run"
    first = train(resume_args(base, data_dir, out, "--resume"))  # 체크포인트가 없으면 처음부터 돈다
    assert run_records(out) == run_records(uninterrupted)
    adapter = (out / "adapter.pt").read_bytes()

    again = train(resume_args(base, data_dir, out, "--resume"))
    assert again == first
    assert (out / "adapter.pt").read_bytes() == adapter
    assert run_records(out) == run_records(uninterrupted)


def test_resume_rejects_other_settings_and_overwrite(workspace, tmp_path, monkeypatch):
    root, data_dir, base = workspace
    out = tmp_path / "run"
    crash_at_update(monkeypatch, 5)
    with pytest.raises(RuntimeError, match="중단"):
        train(resume_args(base, data_dir, out))
    monkeypatch.undo()
    checkpoint = (out / "checkpoint.pt").read_bytes()

    with pytest.raises(ValueError, match="lr"):
        train(resume_args(base, data_dir, out, "--resume", "--lr", "1e-3"))
    with pytest.raises(FileExistsError):
        train(resume_args(base, data_dir, out))
    assert (out / "checkpoint.pt").read_bytes() == checkpoint

    # 결과에 영향이 없는 인자는 달라도 된다
    train(resume_args(base, data_dir, out, "--resume", "--log-every", "2"))
    assert torch.load(out / "checkpoint.pt", weights_only=True)["step"] == 16


# --- 스타일 항 (Task #16 단계 5) ---

from src.data.dataset import StyleInputs  # noqa: E402
from src.style.features import FEATURES  # noqa: E402
from src.train.train import chunk_loss, sha256, style_inputs  # noqa: E402

# 스타일 항 이전 학습(runs/tal_136M/config.json)의 설정 키. alpha = 0이면 그대로여야 기존 체크포인트를 잇는다
CONFIG_KEYS_BEFORE_STYLE = {
    "alpha", "amp", "base", "base_config", "batch_positions", "checkpoint_every", "data_dir", "device", "epochs",
    "eval_amp", "eval_every", "eval_max_moves", "eval_positions", "gamma", "grad_clip", "lam", "log_every",
    "lora_alpha", "lora_dropout", "lora_targets", "lr", "max_moves_per_forward", "max_steps", "no_amp",
    "num_workers", "out", "player", "rank", "resume", "seed", "tau", "temperature", "total_steps",
    "train_positions", "trainable_parameters", "val_positions", "warmup_steps", "weight_decay",
}
MU, SIGMA = [0.05, -1.7, 0.08, 0.09], [0.07, 2.5, 0.67, 0.46]
W_TAL = [0.2, 0.9, 0.35, 0.1]


def write_features(data_dir, base, seed=0, **config):
    """q 캐시와 수 순서가 같은 무작위 특성 캐시 (train·val)."""
    rng = np.random.default_rng(seed)
    arrays = {}
    with np.load(cache_path(data_dir, base)) as cache:
        for split in ("train", "val"):
            offsets, actions = cache[f"{split}_offsets"], cache[f"{split}_actions"]
            f = np.column_stack([rng.uniform(0, 0.3, len(actions)), rng.integers(-9, 3, len(actions)),
                                 rng.integers(-2, 3, len(actions)), rng.integers(0, 4, len(actions))])
            arrays |= {f"{split}_offsets": offsets, f"{split}_actions": actions.astype(np.int16),
                       f"{split}_f": f.astype(np.float32)}
    label = {"player": "tal", "features": list(FEATURES), "limit": None, **config}
    np.savez(data_dir / "features.npz", **arrays, config=np.array(json.dumps(label)))


def write_style_dir(style_dir, data_dir, player="tal", w=W_TAL):
    style_dir.mkdir(parents=True, exist_ok=True)
    norm_path = style_dir / "norm.json"
    norm_path.write_text(json.dumps({"features": list(FEATURES), "mu": MU, "sigma": SIGMA}), encoding="utf-8")
    fingerprint = {"player": player, "features": list(FEATURES), "w": w,
                   "sha256": {"features": sha256(data_dir / "features.npz"), "norm": sha256(norm_path)}}
    (style_dir / f"w_{player}.json").write_text(json.dumps(fingerprint), encoding="utf-8")


@pytest.fixture(scope="module")
def style_workspace(workspace, tmp_path_factory):
    """workspace의 데이터에 특성 캐시를 더한 폴더와 style 폴더."""
    import shutil

    root, data_dir, base = workspace
    style_root = tmp_path_factory.mktemp("style")
    style_data = style_root / "data"
    shutil.copytree(data_dir, style_data)
    write_features(style_data, base)
    write_style_dir(style_root / "style", style_data)
    return style_root, style_data, base, style_root / "style"


@pytest.fixture
def use_style_dir(style_workspace, monkeypatch):
    monkeypatch.setattr("src.train.train.STYLE_DIR", style_workspace[3])
    return style_workspace


def style_batch(style_workspace, count=24) -> Batch:
    _, data_dir, base, style_dir = style_workspace
    dataset = PositionDataset(data_dir, "train", base, StyleInputs(data_dir / "features.npz", style_dir / "norm.json"))
    return collate_fn([dataset[i] for i in range(count)])


def test_dataset_returns_normalized_features_in_move_order(style_workspace):
    _, data_dir, base, style_dir = style_workspace
    batch = style_batch(style_workspace, count=10)
    with np.load(data_dir / "features.npz") as cache:
        raw = cache["train_f"][:batch.num_moves]
        assert np.array_equal(cache["train_actions"][:batch.num_moves], batch.tokens[:, -2].numpy())
    assert batch.features.dtype == torch.float32 and batch.features.shape == (batch.num_moves, len(FEATURES))
    assert np.allclose(batch.features.numpy(), (raw - np.array(MU)) / np.array(SIGMA), atol=1e-5)
    # 특성이 없는 데이터셋은 지금과 같은 4항목이고 Batch.features는 None이다
    plain = load_batch(data_dir, base, count=10)
    assert plain.features is None and plain.to("cpu").features is None
    assert len(PositionDataset(data_dir, "train", base)[0]) == 4
    for name in ("tokens", "owner", "q_base", "target_idx"):
        assert torch.equal(getattr(plain, name), getattr(batch, name))


@pytest.mark.parametrize("max_moves", [1, 50, 10_000])
def test_split_by_moves_carries_features(style_workspace, max_moves):
    batch = style_batch(style_workspace)
    chunks = split_by_moves(batch, max_moves)
    assert torch.equal(torch.cat([chunk.features for chunk in chunks]), batch.features)
    assert all(len(chunk.features) == chunk.num_moves for chunk in chunks)
    assert torch.equal(chunks[0].to("cpu").features, chunks[0].features)


def test_dataset_rejects_features_that_do_not_match_cache(style_workspace, tmp_path):
    import shutil

    _, data_dir, base, style_dir = style_workspace
    shutil.copytree(data_dir, tmp_path / "data")
    path = tmp_path / "data" / "features.npz"
    style = StyleInputs(path, style_dir / "norm.json")
    with np.load(path) as cache:
        arrays = {key: cache[key] for key in cache.files}
    swapped = {**arrays, "train_actions": arrays["train_actions"].copy()}
    swapped["train_actions"][[0, 1]] = swapped["train_actions"][[1, 0]]
    np.savez(path, **swapped)
    with pytest.raises(ValueError, match="순서"):
        PositionDataset(tmp_path / "data", "train", base, style)
    write_features(tmp_path / "data", base, limit=5)
    with pytest.raises(ValueError, match="전체 국면"):
        PositionDataset(tmp_path / "data", "train", base, style)
    path.unlink()
    with pytest.raises(FileNotFoundError, match="특성 캐시"):
        PositionDataset(tmp_path / "data", "train", base, style)


def test_pad_by_owner_keeps_feature_columns():
    from src.train.policy import pad_by_owner

    values = torch.arange(10.0).reshape(5, 2)
    padded, mask = pad_by_owner(values, torch.tensor([0, 0, 1, 1, 1]))
    assert padded.shape == (2, 3, 2) and mask.shape == (2, 3)
    assert padded[0, :2].tolist() == [[0, 1], [2, 3]] and padded[0, 2].tolist() == [0, 0]
    assert padded[1].tolist() == [[4, 5], [6, 7], [8, 9]]


def test_alpha_zero_gives_same_loss_and_gradient_with_or_without_features(style_workspace):
    _, data_dir, base, _ = style_workspace
    with_features = style_batch(style_workspace)
    without = load_batch(data_dir, base, count=24)
    results = []
    model, parameters = lora_model(base)  # LoRA A의 초기값이 전역 난수를 쓰므로 모델 하나로 비교한다
    for batch, objective in ((without, Objective()), (with_features, Objective(w_p=tuple(W_TAL)))):
        model.zero_grad()
        totals = accumulate_gradients(model, batch, objective, max_moves=64)
        results.append((totals, [parameter.grad.clone() for parameter in parameters]))
    assert results[0][0] == results[1][0] and results[0][0]["style"] == 0
    assert all(torch.equal(a, b) for a, b in zip(results[0][1], results[1][1]))


def test_style_loss_matches_hand_calculation(style_workspace):
    batch = style_batch(style_workspace, count=8)
    q = torch.rand(batch.num_moves) * 0.2 + 0.4
    objective = Objective(temperature=0.02, tau=0.02, lam=1.0, alpha=0.7, w_p=tuple(W_TAL))
    loss, parts = chunk_loss(q, batch, objective)

    owner, f = batch.owner.numpy(), batch.features.double().numpy()
    z = q.double().numpy() / 0.02
    expected = []
    for i in range(batch.num_positions):
        rows = owner == i
        p = np.exp(z[rows] - z[rows].max())
        p /= p.sum()
        expected.append(-(p * (f[rows] @ np.array(W_TAL))).sum())
    assert parts["style"].item() == pytest.approx(np.mean(expected), rel=1e-5, abs=1e-6)
    total = parts["imitation"] + 0.7 * parts["style"] + parts["strength"]
    assert loss.item() == pytest.approx(total.item(), rel=1e-6)


def test_alpha_without_features_or_w_is_an_error(style_workspace):
    _, data_dir, base, _ = style_workspace
    q = torch.rand(load_batch(data_dir, base, count=4).num_moves)
    with pytest.raises(ValueError, match="w_p"):
        chunk_loss(q, load_batch(data_dir, base, count=4), Objective(alpha=0.5, w_p=tuple(W_TAL)))
    with pytest.raises(ValueError, match="w_p"):
        chunk_loss(q, style_batch(style_workspace, count=4), Objective(alpha=0.5))


@pytest.mark.parametrize("alpha", [0.5, -2.0])
def test_accumulated_gradient_with_style_equals_single_pass(style_workspace, alpha):
    _, _, base, _ = style_workspace
    batch = style_batch(style_workspace)
    objective = Objective(temperature=0.02, tau=0.0, lam=1.0, alpha=alpha, w_p=tuple(W_TAL))
    model, parameters = lora_model(base)
    single = accumulate_gradients(model, batch, objective, max_moves=10_000)
    expected = [parameter.grad.clone() for parameter in parameters]
    assert single["style"] != 0
    for max_moves in (1, 64):
        model.zero_grad()
        totals = accumulate_gradients(model, batch, objective, max_moves=max_moves)
        for parameter, grad in zip(parameters, expected):
            scale = grad.abs().max().item() + 1e-12
            assert torch.allclose(parameter.grad, grad, atol=1e-4 * scale, rtol=1e-4)
        for name, value in single.items():
            assert totals[name] == pytest.approx(value, rel=1e-4, abs=1e-6)


def test_alpha_zero_needs_no_style_files_and_keeps_config_keys(workspace, tmp_path, monkeypatch):
    root, data_dir, base = workspace
    monkeypatch.setattr("src.train.train.STYLE_DIR", tmp_path / "없는 폴더")
    assert not (data_dir / "features.npz").exists()
    out = tmp_path / "run"
    train(resume_args(base, data_dir, out, "--max-steps", "2"))
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert set(config) == CONFIG_KEYS_BEFORE_STYLE
    assert set(torch.load(out / "checkpoint.pt", weights_only=True)["config"]) == CONFIG_KEYS_BEFORE_STYLE


def test_style_inputs_checks_files(style_workspace, tmp_path):
    import shutil

    _, data_dir, base, style_dir = style_workspace
    inputs, w_p, hashes = style_inputs("tal", data_dir, style_dir)
    assert w_p == tuple(W_TAL) and inputs.features == data_dir / "features.npz"
    assert hashes["features"] == sha256(data_dir / "features.npz") and len(hashes["w"]) == 64

    copy = tmp_path / "style"
    shutil.copytree(style_dir, copy)
    with pytest.raises(FileNotFoundError, match="w_karpov"):
        style_inputs("karpov", data_dir, copy)
    (copy / "w_karpov.json").write_text((copy / "w_tal.json").read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="karpov"):
        style_inputs("karpov", data_dir, copy)
    # norm.json이 w를 추정할 때와 다르다
    (copy / "norm.json").write_text(json.dumps({"features": list(FEATURES), "mu": MU, "sigma": [1, 1, 1, 1]}))
    with pytest.raises(ValueError, match="SHA-256"):
        style_inputs("tal", data_dir, copy)
    (copy / "norm.json").unlink()
    with pytest.raises(FileNotFoundError, match="norm.json"):
        style_inputs("tal", data_dir, copy)


def test_alpha_without_style_files_fails_before_start(workspace, tmp_path, monkeypatch):
    root, data_dir, base = workspace
    monkeypatch.setattr("src.train.train.STYLE_DIR", tmp_path / "style")
    out = tmp_path / "run"
    with pytest.raises(FileNotFoundError, match="features.npz"):
        train(resume_args(base, data_dir, out, "--alpha", "0.5"))
    assert not out.exists()


@pytest.fixture(scope="module")
def style_uninterrupted(style_workspace):
    style_root, data_dir, base, style_dir = style_workspace
    out = style_root / "style_reference"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("src.train.train.STYLE_DIR", style_dir)
        train(resume_args(base, data_dir, out, "--alpha", "0.5"))
    return out


def test_alpha_training_smoke(style_uninterrupted, uninterrupted):
    """CPU 16갱신: 스타일 항이 로그에 남고, 설정에 지문과 파일 해시가 들어가며, α = 0과 결과가 다르다."""
    records = run_records(style_uninterrupted)
    styles = [r["style"] for r in records if r["type"] == "train"]
    assert len(styles) == 16 and all(math.isfinite(s) and s != 0 for s in styles)
    config = json.loads((style_uninterrupted / "config.json").read_text(encoding="utf-8"))
    assert set(config) == CONFIG_KEYS_BEFORE_STYLE | {"style_sha256", "w_p"}
    assert config["w_p"] == W_TAL and set(config["style_sha256"]) == {"features", "norm", "w"}
    reference = torch.load(uninterrupted / "adapter.pt", weights_only=True)["state_dict"]
    styled = torch.load(style_uninterrupted / "adapter.pt", weights_only=True)["state_dict"]
    assert any(not torch.equal(reference[key], styled[key]) for key in reference)


@pytest.mark.parametrize("crashes", [[6], [9, 14]])
def test_alpha_resume_matches_uninterrupted(style_workspace, style_uninterrupted, tmp_path, monkeypatch, crashes):
    _, data_dir, base, style_dir = style_workspace
    out = tmp_path / "run"
    # resume_after_crashes가 monkeypatch.undo()를 부르므로 style 폴더는 따로 바꿔 둔다
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("src.train.train.STYLE_DIR", style_dir)
        resume_after_crashes(base, data_dir, out, monkeypatch, crashes, "--alpha", "0.5")
    assert run_records(out) == run_records(style_uninterrupted)
    assert_same_adapter(style_uninterrupted, out)


def test_alpha_resume_rejects_changed_style_files(use_style_dir, tmp_path, monkeypatch):
    import shutil

    _, data_dir, base, style_dir = use_style_dir
    copy = tmp_path / "style"
    shutil.copytree(style_dir, copy)
    monkeypatch.setattr("src.train.train.STYLE_DIR", copy)
    out = tmp_path / "run"
    crash_at_update(monkeypatch, 5)
    with pytest.raises(RuntimeError, match="중단"):
        train(resume_args(base, data_dir, out, "--alpha", "0.5"))
    monkeypatch.setattr("src.train.train.accumulate_gradients", accumulate_gradients)

    # 지문을 바꾸면 (해시는 맞게 둔 채) 재개 설정 검사에서 거부한다
    write_style_dir(copy, data_dir, w=[0.0, 1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="style_sha256"):
        train(resume_args(base, data_dir, out, "--resume", "--alpha", "0.5"))
    # alpha = 0으로 이으려 해도 거부한다
    with pytest.raises(ValueError, match="alpha"):
        train(resume_args(base, data_dir, out, "--resume"))
    write_style_dir(copy, data_dir)
    train(resume_args(base, data_dir, out, "--resume", "--alpha", "0.5"))
    assert torch.load(out / "checkpoint.pt", weights_only=True)["step"] == 16


def test_negative_alpha_also_uses_style_files(use_style_dir, tmp_path):
    _, data_dir, base, _ = use_style_dir
    out = tmp_path / "run"
    train(resume_args(base, data_dir, out, "--alpha", "-0.5", "--max-steps", "2"))
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["alpha"] == -0.5 and config["w_p"] == W_TAL
    assert all(r["style"] != 0 for r in run_records(out) if r["type"] == "train")
