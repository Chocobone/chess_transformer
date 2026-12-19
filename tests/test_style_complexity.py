"""복잡도 특성과 라벨러 (Task #16 단계 2). Stockfish가 없으면 그 테스트만 건너뛴다."""

import json
import os
import subprocess
from pathlib import Path

import chess
import numpy as np
import pytest

from scripts import label_features as lf
from src.match.stockfish import Stockfish, find_binary, win_prob
from src.model.actions import ordered_legal_moves
from src.style import complexity
from src.style.features import FEATURES, position_features

ROOT = Path(__file__).resolve().parents[1]


def has_stockfish() -> bool:
    try:
        find_binary()
        return True
    except FileNotFoundError:
        return False


needs_stockfish = pytest.mark.skipif(not has_stockfish(), reason="Stockfish가 없다")
MIDDLE = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3"


@pytest.fixture(scope="module")
def sf():
    with Stockfish() as engine:
        yield engine


# ── 복잡도 ───────────────────────────────────────────

@needs_stockfish
def test_intermediate_depth_equals_separate_search(sf):
    board = chess.Board(MIDDLE)
    for move, wins in zip(ordered_legal_moves(board), complexity.move_depth_wins(sf, MIDDLE, (1, 4, 8))):
        board.push(move)
        for depth in (1, 4, 8):
            assert wins[depth] == win_prob(sf.evaluate(board, depth)[1], chess.BLACK)
        board.pop()


@needs_stockfish
def test_complexity_matches_definition_and_is_reproducible(sf):
    first = complexity.position_complexity(sf, MIDDLE, 6)
    wins = complexity.move_depth_wins(sf, MIDDLE, (1, 6))
    assert first == [abs(w[6] - w[1]) for w in wins]
    assert first == complexity.position_complexity(sf, MIDDLE, 6)
    assert any(value > 0 for value in first) and all(0 <= value <= 1 for value in first)


@needs_stockfish
def test_terminal_moves_are_zero(sf):
    fen = "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1"  # 체크메이트와 스테일메이트가 되는 수가 모두 있다
    board = chess.Board(fen)
    moves = ordered_legal_moves(board)
    values = dict(zip([move.uci() for move in moves], complexity.position_complexity(sf, fen, 4)))
    wins = dict(zip([move.uci() for move in moves], complexity.move_depth_wins(sf, fen, (1, 4))))
    assert wins["f7g7"] is None and values["f7g7"] == 0.0
    stalemates = []
    for move in moves:
        board.push(move)
        if board.is_stalemate():
            stalemates.append(move.uci())
        board.pop()
    assert stalemates and all(wins[uci] is None and values[uci] == 0.0 for uci in stalemates)


def test_depth_must_exceed_shallow():
    with pytest.raises(ValueError):
        complexity.position_complexity(None, MIDDLE, 1)


class FakeEngine:
    """정해진 info 줄을 내는 엔진."""

    def __init__(self, infos):
        self.infos = infos

    def analysis(self, board, limit, game=None):
        self.limit = limit
        outer = self

        class Run:
            def __enter__(self):
                return iter(outer.infos)

            def __exit__(self, *exc):
                return False

        return Run()


class FakeStockfish:
    def __init__(self, infos):
        self.engine = FakeEngine(infos)
        self.separate = []

    def _new_game(self):
        return object()

    def evaluate(self, board, depth):
        self.separate.append(depth)
        return None, chess.engine.PovScore(chess.engine.Cp(50), chess.WHITE)


def info(depth, cp, **extra):
    return {"depth": depth, "score": chess.engine.PovScore(chess.engine.Cp(cp), chess.WHITE), **extra}


def test_bound_scores_are_ignored_and_last_exact_score_wins():
    fake = FakeStockfish([{"string": "NNUE"}, info(1, 10), info(2, 999, lowerbound=True), info(2, 20),
                          info(2, -999, upperbound=True)])
    later = FakeStockfish([info(1, 10), info(2, 20), info(2, 999, lowerbound=True)])
    assert complexity.depth_wins(later, chess.Board(), (1, 2), chess.WHITE) == complexity.depth_wins(
        fake, chess.Board(), (1, 2), chess.WHITE)
    wins = complexity.depth_wins(fake, chess.Board(), (1, 2), chess.WHITE)
    expect = {d: win_prob(info(d, cp)["score"], chess.WHITE) for d, cp in ((1, 10), (2, 20))}
    assert wins == expect and fake.separate == []
    assert fake.engine.limit.depth == 2


def test_missing_depth_is_searched_separately():
    fake = FakeStockfish([info(1, 10)])
    wins = complexity.depth_wins(fake, chess.Board(), (1, 6), chess.WHITE)
    assert fake.separate == [6]
    assert wins[6] == win_prob(info(6, 50)["score"], chess.WHITE)


def test_win_is_from_the_movers_side():
    fake = FakeStockfish([info(1, 300)])  # 백이 좋다
    board = chess.Board()
    assert complexity.depth_wins(fake, board, (1,), chess.WHITE)[1] > 0.5
    assert complexity.depth_wins(fake, board, (1,), chess.BLACK)[1] < 0.5


# ── 깊이 규칙 ────────────────────────────────────────

def test_choose_depth_rule():
    good, bad = [0.95, 0.92, 0.91], [0.95, 0.89, 0.91]
    hours = {8: 10.0, 10: 20.0, 12: 40.0}
    assert lf.choose_depth({8: good, 10: good, 12: good}, hours) == 8
    assert lf.choose_depth({8: bad, 10: good, 12: good}, hours) == 10  # 한 기사라도 낮으면 안 된다
    assert lf.choose_depth({8: bad, 10: bad, 12: bad}, hours) is None
    assert lf.choose_depth({8: bad, 10: bad, 12: good}, {8: 1, 10: 1, 12: 48.1}) is None  # 시간 초과
    assert lf.choose_depth({8: [0.9] * 3, 10: good, 12: good}, {8: 48.0, 10: 1, 12: 1}) == 8  # 경계는 통과


def test_spearman():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert lf.spearman(x, x ** 3) == pytest.approx(1.0)
    assert lf.spearman(x, -x) == pytest.approx(-1.0)
    assert lf.ranks(np.array([5.0, 1.0, 5.0])).tolist() == [2.5, 1.0, 2.5]


# ── 라벨러 ───────────────────────────────────────────

@pytest.fixture
def small_data(tmp_path, monkeypatch):
    """기사 tal의 국면 몇 개짜리 입력과 그에 맞는 q 캐시."""
    board = chess.Board()
    fens = []
    for san in ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Bxc6", "dxc6"]:
        fens.append(board.fen())
        board.push_san(san)
    folder = tmp_path / "tal"
    folder.mkdir()
    arrays = {}
    for split, part in (("train", fens[:5]), ("val", fens[5:])):
        with open(folder / f"{split}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps({"fen": fen}) + "\n" for fen in part)
        rows = [lf.actions_of(fen) for fen in part]
        arrays[f"{split}_offsets"] = np.concatenate([[0], np.cumsum([len(row) for row in rows])])
        arrays[f"{split}_actions"] = np.concatenate(rows).astype(np.int16)
        arrays[f"{split}_q"] = np.zeros(len(arrays[f"{split}_actions"]), np.float32)
    np.savez(folder / "base_q_136M.npz", **arrays)
    monkeypatch.setattr(lf, "data_dir", lambda player: tmp_path / player)
    monkeypatch.setattr(lf, "SHARD", 2)
    return tmp_path, fens


@needs_stockfish
def test_label_resume_and_merge(small_data, sf, capsys):
    root, fens = small_data
    out = root / "shards"
    lf.label("tal", 4, 2, out)
    shards = sorted(path.name for path in (out / "tal").glob("*.npz"))
    assert shards == ["train_0000.npz", "train_0001.npz", "train_0002.npz", "val_0000.npz", "val_0001.npz"]

    # 지운 조각만 다시 만들고 값이 같다
    target = out / "tal" / "train_0001.npz"
    before = np.load(target)["f"]
    times = {path.name: path.stat().st_mtime_ns for path in (out / "tal").glob("*.npz")}
    target.unlink()
    lf.label("tal", 4, 2, out)
    assert np.array_equal(np.load(target)["f"], before)
    for path in (out / "tal").glob("*.npz"):
        if path != target:
            assert path.stat().st_mtime_ns == times[path.name]

    merged = lf.merge("tal", out)
    with np.load(merged) as data, np.load(root / "tal" / "base_q_136M.npz") as cache:
        for split, part in (("train", fens[:5]), ("val", fens[5:])):
            assert np.array_equal(data[f"{split}_offsets"], cache[f"{split}_offsets"])
            assert np.array_equal(data[f"{split}_actions"], cache[f"{split}_actions"])
            f = data[f"{split}_f"]
            assert f.dtype == np.float32 and f.shape == (len(cache[f"{split}_actions"]), len(FEATURES))
            expected = np.concatenate([
                np.column_stack([complexity.position_complexity(sf, fen, 4), position_features(fen)]) for fen in part])
            assert np.array_equal(f, expected.astype(np.float32))
        assert json.loads(str(data["config"]))["depth"] == 4


@needs_stockfish
def test_label_searches_each_fen_once(small_data, sf, monkeypatch):
    """같은 FEN이 조각 안, 조각 사이, split 사이에서 겹쳐도 한 번만 계산하고, 이어서 돌려도 값이 같다."""
    root, fens = small_data
    a, b, c = fens[0], fens[1], fens[2]
    parts = {"train": [a, a, b, a, c], "val": [b, c]}  # SHARD = 2
    for split, part in parts.items():
        with open(root / "tal" / f"{split}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps({"fen": fen}) + "\n" for fen in part)

    asked = []

    class Pool:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def imap(self, function, tasks, chunksize=1):
            for task in tasks:
                asked.append(task[0])
                yield np.column_stack([complexity.position_complexity(sf, task[0], task[1]),
                                       position_features(task[0])]).astype(np.float32)

    monkeypatch.setattr(lf, "make_pool", lambda workers: Pool())
    out = root / "shards"
    lf.label("tal", 4, 1, out)
    assert asked == [a, b, c]
    for split, part in parts.items():
        for number, first in enumerate(range(0, len(part), 2)):
            with np.load(out / "tal" / f"{split}_{number:04d}.npz") as shard:
                for fen, rows in zip(part[first:first + 2], np.split(shard["f"], shard["offsets"][1:-1])):
                    expected = np.column_stack([complexity.position_complexity(sf, fen, 4), position_features(fen)])
                    assert np.array_equal(rows, expected.astype(np.float32))

    # 이어서 할 때는 앞 조각에서 이미 구한 값을 쓴다
    targets = [out / "tal" / name for name in ("train_0002.npz", "val_0000.npz")]  # val은 앞 조각의 b, c를 쓴다
    before = [dict(np.load(target)) for target in targets]
    for target in targets:
        target.unlink()
    asked.clear()
    lf.label("tal", 4, 1, out)
    assert asked == [c]
    for target, arrays in zip(targets, before):
        with np.load(target) as shard:
            assert all(np.array_equal(shard[name], array) for name, array in arrays.items())


@needs_stockfish
def test_label_refuses_other_settings(small_data):
    root, _ = small_data
    lf.label("tal", 4, 1, root / "shards")
    with pytest.raises(ValueError, match="depth"):
        lf.label("tal", 5, 1, root / "shards")


@needs_stockfish
def test_merge_refuses_missing_shard_and_wrong_order(small_data):
    root, _ = small_data
    out = root / "shards"
    lf.label("tal", 4, 1, out)
    path = root / "tal" / "base_q_136M.npz"
    with np.load(path) as cache:
        arrays = dict(cache)
    changed = dict(arrays, train_actions=arrays["train_actions"][::-1].copy())
    np.savez(path, **changed)
    with pytest.raises(ValueError, match="순서"):
        lf.merge("tal", out)
    np.savez(path, **arrays)
    (out / "tal" / "val_0001.npz").unlink()
    with pytest.raises(FileNotFoundError):
        lf.merge("tal", out)


def test_merge_refuses_nan(small_data):
    root, _ = small_data
    folder = root / "shards" / "tal"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps({"depth": 4}), encoding="utf-8")
    with np.load(root / "tal" / "base_q_136M.npz") as cache:
        for split in ("train", "val"):
            offsets, actions = cache[f"{split}_offsets"], cache[f"{split}_actions"]
            for number, first in enumerate(range(0, len(offsets) - 1, 2)):
                last = min(first + 2, len(offsets) - 1)
                span = slice(offsets[first], offsets[last])
                f = np.zeros((offsets[last] - offsets[first], 4), np.float32)
                if split == "val" and number == 0:
                    f[0, 0] = np.nan
                np.savez(folder / f"{split}_{number:04d}.npz", offsets=offsets[first:last + 1] - offsets[first],
                         actions=actions[span], f=f)
    with pytest.raises(ValueError, match="유한"):
        lf.merge("tal", root / "shards")


@needs_stockfish
def test_pilot_small(small_data, monkeypatch):
    root, _ = small_data
    monkeypatch.setattr(lf, "PLAYERS", {"tal": None})
    monkeypatch.setattr(lf, "PILOT_DEPTHS", (3, 4))
    monkeypatch.setattr(lf, "PILOT_REFERENCE", 5)
    result = lf.pilot([1, 2], root / "pilot", positions=3, check_moves=9)
    assert result["compared"] == 9 and set(result["different"].values()) == {0}
    assert set(result["speed"]) == {"1:3", "1:4", "2:3", "2:4"}
    saved = json.loads((root / "pilot" / "pilot.json").read_text(encoding="utf-8"))
    assert saved["players"]["tal"]["moves"] > 50


# ── 서버 작업 스크립트 ───────────────────────────────

def run_script(args, tmp_path, **env):
    site = tmp_path / "site.env"
    site.write_text(f"REPO_DIR={ROOT}\nSBATCH_PARTITION=part\nSBATCH_TIME=1:00:00\nSBATCH_EXTRA=--nodelist=n1\n"
                    "SBATCH_GRES=gpu:1\n", encoding="utf-8")
    return subprocess.run(["bash", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "SITE_ENV": str(site), "SBATCH_DRY_RUN": "1", **env})


def test_submit_label_dry_run(tmp_path):
    result = run_script(["gpu_train/submit_label.sh", "pilot"], tmp_path, LABEL_CPUS="8")
    assert result.returncode == 0, result.stderr
    assert "--job-name=style_pilot" in result.stdout and "--cpus-per-task=8" in result.stdout
    assert "--nodelist=n1" in result.stdout and "--partition=part" in result.stdout
    assert "--gres" not in result.stdout  # GPU를 쓰지 않는다
    assert result.stdout.strip().endswith("gpu_train/label.sbatch pilot")

    result = run_script(["gpu_train/submit_label.sh", "label", "tal", "karpov"], tmp_path, LABEL_DEPTH="10")
    lines = result.stdout.strip().splitlines()
    assert result.returncode == 0 and len(lines) == 2
    assert "--job-name=style_label_tal" in lines[0] and lines[1].endswith("gpu_train/label.sbatch label karpov")
    assert all("LABEL_DEPTH=10" in line for line in lines)


@pytest.mark.parametrize("args, env", [
    ([], {}), (["other"], {}), (["pilot", "tal"], {}), (["label"], {"LABEL_DEPTH": "10"}),
    (["label", "tal"], {}), (["label", "tal"], {"LABEL_DEPTH": "x"}),
    (["label", "carlsen"], {"LABEL_DEPTH": "10"}), (["label", "tal", "tal"], {"LABEL_DEPTH": "10"}),
])
def test_submit_label_rejects(args, env, tmp_path):
    assert run_script(["gpu_train/submit_label.sh", *args], tmp_path, **env).returncode != 0


@pytest.mark.parametrize("script", ["label.sbatch", "submit_label.sh"])
def test_scripts_parse(script):
    assert subprocess.run(["bash", "-n", f"gpu_train/{script}"], cwd=ROOT).returncode == 0
