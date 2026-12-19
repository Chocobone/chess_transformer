"""gpu_train/check_run.py: 회수한 학습 폴더를 학습 정의와 대조한다 (Task #18)."""

import hashlib
import json
import math

import pytest

from gpu_train import check_run

W_TAL = [0.18, 0.92, 0.35, 0.01]
FEATURES_HASH = "f" * 64


def write_style(root):
    """가짜 style 폴더와 입력 목록. 내용은 해시만 맞으면 된다."""
    style = root / "style"
    style.mkdir()
    (style / "norm.json").write_text('{"mu": [0, 0, 0, 0]}\n', encoding="utf-8", newline="\n")
    (style / "w_tal.json").write_text(json.dumps({"player": "tal", "w": W_TAL}) + "\n", encoding="utf-8", newline="\n")
    manifest = root / "inputs.sha256"
    manifest.write_text(f"# 주석\n{'0' * 64}  base_model/136M.pt\n{FEATURES_HASH}  data/processed/tal/features.npz\n",
                        encoding="utf-8", newline="\n")
    hashes = {"features": FEATURES_HASH,
              "norm": hashlib.sha256((style / "norm.json").read_bytes()).hexdigest(),
              "w": hashlib.sha256((style / "w_tal.json").read_bytes()).hexdigest()}
    return style, manifest, hashes


def write_run(folder, run_id, hashes=None, total=60, steps=(20, 40, 60), style=0.0, done=True, **overrides):
    """학습 정의대로 만든 가짜 학습 폴더. 워밍업은 train.py처럼 전체 갱신의 10%로 줄여 기록한다."""
    folder.mkdir(parents=True)
    config = check_run.expected_config(run_id)
    config |= {"total_steps": total, "device": "cuda", "warmup_steps": min(config["warmup_steps"], max(1, total // 10))}
    if hashes is not None:
        config |= {"style_sha256": hashes, "w_p": W_TAL}
    config |= overrides
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    records = [{"type": "baseline", "imitation": 1.4}]
    for step in steps:
        records.append({"type": "train", "step": step, "loss": 1.0, "imitation": 1.2, "style": style,
                        "strength": 0.005, "grad_norm": 0.5, "elapsed": 36.0 * step, "max_memory_gib": 4.5})
    records.append({"type": "eval", "step": steps[-1], "imitation": 1.1})
    (folder / "log.jsonl").write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    if done:
        (folder / "DONE").write_text("끝\n", encoding="utf-8")
    return folder


@pytest.fixture
def style_setup(tmp_path):
    return write_style(tmp_path)


def run_check(run_id, folder, style_setup):
    style, manifest, _ = style_setup
    return check_run.check(run_id, folder, style_dir=style, manifest=manifest)


def test_alpha_run_passes(tmp_path, style_setup):
    folder = write_run(tmp_path / "R4", "R4", hashes=style_setup[2], style=-0.7)
    problems, summary = run_check("R4", folder, style_setup)
    assert problems == []
    assert (summary["alpha"], summary["last_step"], summary["max_memory_gib"]) == (8.46444, 60, 4.5)
    assert summary["elapsed_hours"] == round(36.0 * 60 / 3600, 2)


def test_alpha_zero_run_passes(tmp_path, style_setup):
    folder = write_run(tmp_path / "R1", "R1")
    assert run_check("R1", folder, style_setup)[0] == []


def test_device_may_differ(tmp_path, style_setup):
    folder = write_run(tmp_path / "R1", "R1", device="cpu")
    assert run_check("R1", folder, style_setup)[0] == []


@pytest.mark.parametrize("key, value", [("alpha", 2.53933), ("lam", 0.0), ("seed", 0), ("lr", 2e-4),
                                        ("player", "karpov"), ("max_steps", 50)])
def test_config_mismatch(tmp_path, style_setup, key, value):
    folder = write_run(tmp_path / "R4", "R4", hashes=style_setup[2], style=-0.7, **{key: value})
    problems = run_check("R4", folder, style_setup)[0]
    assert any(problem.startswith(f"{key}:") for problem in problems)


def test_short_run_records_reduced_warmup(tmp_path, style_setup):
    # smoke_alpha (2026-12-15 서버): 50갱신이라 config.json의 warmup_steps가 5로 기록된다
    folder = write_run(tmp_path / "smoke_alpha", "smoke_alpha", hashes=style_setup[2], total=50, steps=(20, 40, 50),
                       style=-0.7)
    assert json.loads((folder / "config.json").read_text(encoding="utf-8"))["warmup_steps"] == 5
    assert run_check("smoke_alpha", folder, style_setup)[0] == []


@pytest.mark.parametrize("total, warmup", [(50, 6), (50, 200), (7455, 199), (7455, 745)])
def test_warmup_mismatch(tmp_path, style_setup, total, warmup):
    folder = write_run(tmp_path / "R4", "R4", hashes=style_setup[2], total=total, steps=(20, total), style=-0.7,
                       warmup_steps=warmup)
    assert run_check("R4", folder, style_setup)[0] == [
        f"warmup_steps: config.json {warmup}, 정의 {check_run.effective_warmup(200, total)}"]


def test_effective_warmup_matches_train():
    import inspect
    from src.train import train
    assert "warmup_steps = min(args.warmup_steps, max(1, total_steps // 10))" in inspect.getsource(train.train)
    assert [check_run.effective_warmup(200, total) for total in (1, 9, 50, 2000, 7455)] == [1, 1, 5, 200, 200]


def test_missing_config_key(tmp_path, style_setup):
    folder = write_run(tmp_path / "R1", "R1")
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    del config["temperature"]
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    assert "config.json에 temperature가 없다" in run_check("R1", folder, style_setup)[0]


@pytest.mark.parametrize("key", ["features", "norm", "w"])
def test_style_hash_mismatch(tmp_path, style_setup, key):
    hashes = style_setup[2] | {key: "0" * 64}
    folder = write_run(tmp_path / "R4", "R4", hashes=hashes, style=-0.7)
    problems = run_check("R4", folder, style_setup)[0]
    assert any(problem.startswith(f"style_sha256.{key}:") for problem in problems)


def test_w_p_mismatch(tmp_path, style_setup):
    folder = write_run(tmp_path / "R4", "R4", hashes=style_setup[2], style=-0.7)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    config["w_p"] = [0.0, 1.0, 0.0, 0.0]
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    assert any(problem.startswith("w_p:") for problem in run_check("R4", folder, style_setup)[0])


def test_alpha_run_without_style_keys(tmp_path, style_setup):
    folder = write_run(tmp_path / "R4", "R4", style=-0.7)
    problems = run_check("R4", folder, style_setup)[0]
    assert "α ≠ 0인데 config.json에 style_sha256이 없다" in problems
    assert any(problem.startswith("w_p:") for problem in problems)


def test_alpha_zero_run_with_style_keys(tmp_path, style_setup):
    folder = write_run(tmp_path / "R1", "R1", hashes=style_setup[2])
    problems = run_check("R1", folder, style_setup)[0]
    assert "α = 0인데 config.json에 style_sha256 키가 있다" in problems
    assert "α = 0인데 config.json에 w_p 키가 있다" in problems


def test_not_done(tmp_path, style_setup):
    folder = write_run(tmp_path / "R1", "R1", done=False)
    assert "DONE이 없다 (학습이 끝나지 않았다)" in run_check("R1", folder, style_setup)[0]


def test_stopped_early(tmp_path, style_setup):
    folder = write_run(tmp_path / "R1", "R1", steps=(20, 40))
    assert "마지막 train 기록의 갱신 40, total_steps 60" in run_check("R1", folder, style_setup)[0]


def test_no_train_records(tmp_path, style_setup):
    folder = write_run(tmp_path / "R1", "R1")
    lines = (folder / "log.jsonl").read_text(encoding="utf-8").splitlines()
    (folder / "log.jsonl").write_text("\n".join(line for line in lines if '"train"' not in line), encoding="utf-8")
    assert "log.jsonl에 train 기록이 없다" in run_check("R1", folder, style_setup)[0]


@pytest.mark.parametrize("key", check_run.FINITE_KEYS)
@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_non_finite_values(tmp_path, style_setup, key, value):
    folder = write_run(tmp_path / "R1", "R1")
    lines = (folder / "log.jsonl").read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[2])
    record[key] = value
    lines[2] = json.dumps(record)  # NaN, Infinity로 저장된다 (json 기본 동작, 학습 로그도 같다)
    (folder / "log.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    problems = run_check("R1", folder, style_setup)[0]
    assert f"갱신 40: 유한하지 않거나 없는 값 {key}" in problems


def test_missing_value_is_reported(tmp_path, style_setup):
    folder = write_run(tmp_path / "R1", "R1")
    lines = (folder / "log.jsonl").read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[1])
    del record["grad_norm"]
    lines[1] = json.dumps(record)
    (folder / "log.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert "갱신 20: 유한하지 않거나 없는 값 grad_norm" in run_check("R1", folder, style_setup)[0]


def test_style_term_must_be_on_for_alpha_runs(tmp_path, style_setup):
    folder = write_run(tmp_path / "R4", "R4", hashes=style_setup[2], style=0.0)
    assert "α ≠ 0인데 스타일 항이 모든 기록에서 0이다" in run_check("R4", folder, style_setup)[0]


def test_style_term_must_be_off_for_alpha_zero_runs(tmp_path, style_setup):
    folder = write_run(tmp_path / "R1", "R1", style=-0.3)
    assert "α = 0인데 스타일 항이 0이 아닌 기록이 있다" in run_check("R1", folder, style_setup)[0]


def test_missing_files(tmp_path, style_setup):
    with pytest.raises(FileNotFoundError):
        run_check("R1", tmp_path / "없음", style_setup)


def test_main_exit_codes(tmp_path, capsys):
    assert check_run.main(["R11", "--dir", str(tmp_path)]) == 2
    assert check_run.main(["R1", "--dir", str(tmp_path / "없음")]) == 2


def test_main_on_alpha_zero_folder(tmp_path, capsys):
    folder = write_run(tmp_path / "R1", "R1")
    assert check_run.main(["R1", "--dir", str(folder)]) == 0
    assert capsys.readouterr().out.rstrip().endswith("통과")
    (folder / "DONE").unlink()
    assert check_run.main(["R1", "--dir", str(folder)]) == 1
    assert "DONE이 없다" in capsys.readouterr().out


def test_manifest_hashes(tmp_path, style_setup):
    _, manifest, _ = style_setup
    assert check_run.manifest_hashes(manifest) == {"base_model/136M.pt": "0" * 64,
                                                   "data/processed/tal/features.npz": FEATURES_HASH}


def test_real_manifest_has_features_for_every_player():
    hashes = check_run.manifest_hashes()
    for player in ("tal", "karpov", "smyslov"):
        assert len(hashes[f"data/processed/{player}/features.npz"]) == 64
