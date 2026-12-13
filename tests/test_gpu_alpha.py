"""Task #16 단계 6: a₁·a₂ 측정 서버 실행 틀 (문법, 제출 명령, 로컬 실행)."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from tests.test_measure_alpha import tiny  # noqa: F401  (픽스처)

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ["gpu_train/alpha.sbatch", "gpu_train/submit_alpha.sh"]


def run_script(*args, env=None):
    return subprocess.run(["bash", *args], cwd=ROOT, capture_output=True, text=True, env={**os.environ, **(env or {})})


@pytest.fixture
def site_env(tmp_path):
    path = tmp_path / "site.env"
    path.write_text("REPO_DIR=/srv/repo\nSBATCH_PARTITION=gpu\nSBATCH_GRES=gpu:1\nSBATCH_TIME=10:00:00\n"
                    "SBATCH_CPUS=4\nSBATCH_MEM=32G\nSBATCH_ACCOUNT=\nSBATCH_EXTRA=--nodelist=moana-u1\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("script", SCRIPTS)
def test_scripts_parse(script):
    assert run_script("-n", script).returncode == 0


@pytest.mark.parametrize("script", SCRIPTS)
def test_scripts_use_lf(script):
    assert b"\r\n" not in (ROOT / script).read_bytes()


def test_submit_alpha_dry_run(site_env):
    result = run_script("gpu_train/submit_alpha.sh", env={"SITE_ENV": str(site_env), "SBATCH_DRY_RUN": "1"})
    assert result.returncode == 0, result.stderr
    command = result.stdout.split()
    assert command[:2] == ["sbatch", "--parsable"]
    for option in ("--job-name=alpha", "--output=runs/gpu/logs/%x_%j.out", "--chdir=/srv/repo", "--partition=gpu",
                   "--gres=gpu:1", "--time=10:00:00", "--cpus-per-task=4", "--mem=32G", "--nodelist=moana-u1"):
        assert option in command
    assert command[-1] == "gpu_train/alpha.sbatch"
    assert not any(option.startswith("--account") for option in command)  # 빈 값은 옵션을 붙이지 않는다


def test_submit_alpha_rejects_arguments(site_env):
    result = run_script("gpu_train/submit_alpha.sh", "tal", env={"SITE_ENV": str(site_env), "SBATCH_DRY_RUN": "1"})
    assert result.returncode == 1 and "인자 없음" in result.stderr


def test_alpha_sbatch_runs_locally(tiny, tmp_path):  # noqa: F811
    root, data_dir, base = tiny
    out = tmp_path / "alpha"
    args = (f"--players tal --base {base} --data-root {root / 'data'} --style-dir {root / 'style'} --batches 2 "
            "--batch-positions 8 --rank 4 --lora-alpha 8 --device cpu")
    result = run_script("gpu_train/alpha.sbatch", env={"SITE_ENV": str(tmp_path / "none.env"), "ALPHA_OUT": str(out),
                                                       "ALPHA_ARGS": args, "ALPHA_SKIP_INPUT_CHECK": "1"})
    assert result.returncode == 0, result.stdout + result.stderr
    alpha = json.loads((out / "alpha.json").read_text(encoding="utf-8"))
    assert alpha["players"]["tal"]["batches"] == 2
    meta = next(out.glob("meta_*.txt")).read_text(encoding="utf-8")
    assert "git HEAD" in meta and "종료 코드 0" in meta


def test_alpha_sbatch_reports_failure(tmp_path):
    out = tmp_path / "alpha"
    result = run_script("gpu_train/alpha.sbatch", env={"SITE_ENV": str(tmp_path / "none.env"), "ALPHA_OUT": str(out),
                                                       "ALPHA_ARGS": f"--style-dir {tmp_path} --device cpu",
                                                       "ALPHA_SKIP_INPUT_CHECK": "1"})
    assert result.returncode == 1
    assert "종료 코드 1" in next(out.glob("meta_*.txt")).read_text(encoding="utf-8")
