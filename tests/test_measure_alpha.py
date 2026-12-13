"""a₁·a₂ 기울기 측정 (Task #16 단계 6)."""

import json
import sys

import numpy as np
import pytest
import torch

from scripts import measure_alpha
from scripts.cache_base_q import build_cache
from src.data.dataset import PositionDataset, StyleInputs, collate_fn
from src.model.lora import LoRALinear, inject_lora
from src.model.transformer import ActionValueTransformer, load_base, save_base
from src.train.losses import imitation_loss, style_loss
from src.train.policy import pad_by_owner, policy_from_q
from tests.test_train import TINY, W_TAL, random_records, write_features, write_style_dir


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """data/tal (jsonl, q 캐시, 특성 캐시), style 폴더, 소형 베이스."""
    root = tmp_path_factory.mktemp("alpha")
    data_dir = root / "data" / "tal"
    data_dir.mkdir(parents=True)
    for split, count, seed in (("train", 100, 1), ("val", 20, 2)):
        with open(data_dir / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for record in random_records(count, seed):
                f.write(json.dumps(record) + "\n")
    torch.manual_seed(0)
    base = root / "tiny.pt"
    save_base(ActionValueTransformer(TINY), base)
    build_cache(load_base(base).eval(), data_dir, base, batch_moves=200)
    write_features(data_dir, base)
    write_style_dir(root / "style", data_dir)
    return root, data_dir, base


def args_for(root, base, *extra):
    return measure_alpha.build_parser().parse_args([
        "--players", "tal", "--base", str(base), "--data-root", str(root / "data"), "--style-dir", str(root / "style"),
        "--out", str(root / "out.json"), "--batches", "3", "--batch-positions", "16", "--rank", "4",
        "--lora-alpha", "8", "--device", "cpu", *extra])


def model_with_nonzero_b(base):
    model = load_base(base)
    parameters = inject_lora(model, rank=4, alpha=8)
    torch.manual_seed(3)
    for module in model.modules():
        if isinstance(module, LoRALinear):
            torch.nn.init.normal_(module.lora_B, std=0.05)
    return model, parameters


def test_gradient_norms_match_single_pass_by_hand(tiny):
    root, data_dir, base = tiny
    dataset = PositionDataset(data_dir, "train", base, StyleInputs(data_dir / "features.npz", root / "style" / "norm.json"))
    batch = collate_fn([dataset[i] for i in range(20)])
    model, parameters = model_with_nonzero_b(base)
    w = torch.tensor(W_TAL)

    expected = {}
    for term in ("imitation", "style"):
        model.zero_grad()
        log_pi, mask = policy_from_q(model.win_prob(batch.tokens), batch.owner, 0.02)
        if term == "imitation":
            loss = imitation_loss(log_pi, batch.target_idx)
        else:
            loss = style_loss(log_pi, pad_by_owner(batch.features, batch.owner)[0], w, mask)
        loss.backward()
        expected[term] = (loss.item(), torch.sqrt(sum((p.grad ** 2).sum() for p in parameters)).item())

    for max_moves in (10_000, 40, 1):
        got = measure_alpha.batch_gradient_norms(model, parameters, batch, w, 0.02, max_moves, amp=False)
        for term, (loss, norm) in expected.items():
            assert got[f"{term}_loss"] == pytest.approx(loss, rel=1e-4)
            assert got[f"{term}_grad_norm"] == pytest.approx(norm, rel=1e-4)
    assert all(p.grad is None for p in parameters)  # 측정 뒤 기울기를 남기지 않는다


def test_measure_player(tiny):
    root, data_dir, base = tiny
    result = measure_alpha.measure_player("tal", args_for(root, base))
    assert result["batches"] == 3 and [row["positions"] for row in result["rows"]] == [16, 16, 16]
    imit, style = result["imitation_grad_norm_mean"], result["style_grad_norm_mean"]
    assert imit == pytest.approx(np.mean([row["imitation_grad_norm"] for row in result["rows"]]))
    assert imit > 0 and style > 0
    assert result["alpha"]["a1"] == pytest.approx(0.3 * imit / style)
    assert result["alpha"]["a2"] == pytest.approx(imit / style)
    assert result["w_p"] == W_TAL and set(result["style_sha256"]) == {"features", "norm", "w"}
    again = measure_alpha.measure_player("tal", args_for(root, base))
    assert again["rows"] == result["rows"]
    other = measure_alpha.measure_player("tal", args_for(root, base, "--seed", "2"))
    assert other["rows"] != result["rows"]


def test_batches_follow_training_sampler(tiny):
    """배치는 학습과 같은 샘플러(seed 1의 RandomSampler)의 앞 배치다."""
    root, data_dir, base = tiny
    from src.train.train import ResumableBatchSampler

    dataset = PositionDataset(data_dir, "train", base)
    training = list(ResumableBatchSampler(dataset, 16, torch.Generator().manual_seed(1)))[:3]
    seen = []
    original = measure_alpha.collate_fn

    def spy(items):
        seen.append([item[0] for item in items])
        return original(items)

    measure_alpha.collate_fn = spy
    try:
        measure_alpha.measure_player("tal", args_for(root, base))
    finally:
        measure_alpha.collate_fn = original
    assert seen == [[dataset.fens[i] for i in batch] for batch in training]


def test_summarize_takes_median():
    players = {name: {"alpha": {"a1": a1, "a2": a2}} for name, a1, a2 in
               (("tal", 0.3, 1.0), ("karpov", 0.9, 3.0), ("smyslov", 0.6, 2.0))}
    assert measure_alpha.summarize(players) == {"a1": 0.6, "a2": 2.0}


def test_main_writes_result(tiny, monkeypatch):
    root, data_dir, base = tiny
    monkeypatch.setattr(sys, "argv", ["measure_alpha.py", *sys_args(root, base)])
    measure_alpha.main()
    result = json.loads((root / "out.json").read_text(encoding="utf-8"))
    assert result["median"] is None  # 세 기사를 다 재지 않으면 중앙값을 내지 않는다
    assert result["ratios"] == {"a1": 0.3, "a2": 1.0} and result["settings"]["batches"] == 3
    assert set(result["players"]) == {"tal"}


def sys_args(root, base):
    return ["--players", "tal", "--base", str(base), "--data-root", str(root / "data"), "--style-dir",
            str(root / "style"), "--out", str(root / "out.json"), "--batches", "3", "--batch-positions", "16",
            "--rank", "4", "--lora-alpha", "8", "--device", "cpu"]


def test_missing_style_files_is_an_error(tiny, tmp_path):
    root, data_dir, base = tiny
    args = args_for(root, base)
    args.style_dir = tmp_path
    with pytest.raises(FileNotFoundError, match="norm.json"):
        measure_alpha.measure_player("tal", args)
