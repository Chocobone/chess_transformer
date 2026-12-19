"""스타일 특성(정규화 전)을 합법수 전체에 대해 계산한다 (Task #16).

    python scripts/label_features.py pilot --workers 1 4 16 --out runs/style/pilot
    python scripts/label_features.py label --player tal --depth 10 --workers 16
    python scripts/label_features.py merge --player tal

label은 국면 1,000개 조각마다 `runs/style/shards/{기사}/{split}_{번호}.npz`를 남긴다. 끊기면 같은 명령으로 다시 내고,
끝난 조각은 건너뛴다. 설정(깊이, Stockfish, 입력)이 다르면 거부한다.
merge는 조각을 합쳐 `data/processed/{기사}/features.npz`를 만든다. 형식은 다음과 같고 q 캐시와 수 순서가 같다.

    {split}_offsets[N + 1]  국면 i의 합법수는 [offsets[i], offsets[i + 1]) 구간
    {split}_actions[M]      합법수의 행동 번호
    {split}_f[M, 4]         정규화 전 특성 (float32, 열 순서는 src.style.features.FEATURES)
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import chess
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.match.stockfish import Stockfish  # noqa: E402
from src.model.actions import MOVE_TO_ACTION, ordered_legal_moves  # noqa: E402
from src.players import PLAYERS  # noqa: E402
from src.style.complexity import SHALLOW, move_depth_wins, position_complexity  # noqa: E402
from src.style.features import FEATURES, position_features  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val")
SHARD = 1000
PILOT_DEPTHS = (14, 16)  # 첫 파일럿의 {8, 10, 12}, 기준 14에서는 만족하는 깊이가 없었다 (단계 2 보고서)
PILOT_REFERENCE = 18
TOTAL_MOVES = 9_000_160  # 세 기사 train + val 합법수 (q 캐시에서 셈)
MIN_SPEARMAN = 0.9  # 깊이 규칙 (구현 계획서 단계 2에서 고정)
MAX_HOURS = 48.0

_sf: Stockfish | None = None  # 작업 프로세스마다 하나


def data_dir(player: str) -> Path:
    return ROOT / "data" / "processed" / player


def read_fens(player: str, split: str) -> list[str]:
    with open(data_dir(player) / f"{split}.jsonl", encoding="utf-8") as f:
        return [json.loads(line)["fen"] for line in f]


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def actions_of(fen: str) -> list[int]:
    return [MOVE_TO_ACTION[move.uci()] for move in ordered_legal_moves(chess.Board(fen))]


def init_worker() -> None:
    global _sf
    _sf = Stockfish()


def position_rows(task: tuple[str, int]) -> np.ndarray:
    """한 국면 → [합법수 개수, 4] (FEATURES 순서)."""
    fen, depth = task
    complexity = np.array(position_complexity(_sf, fen, depth), dtype=np.float32)
    return np.column_stack([complexity, position_features(fen)]).astype(np.float32)


def position_wins(task: tuple[str, tuple[int, ...]]) -> list:
    return move_depth_wins(_sf, *task)


def make_pool(workers: int):
    # 부모의 스레드·엔진 상태를 물려받지 않도록 spawn을 쓴다
    return mp.get_context("spawn").Pool(workers, initializer=init_worker)


def save_atomic(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as f:
        np.savez(f, **arrays)
    os.replace(temporary, path)


# ── label ────────────────────────────────────────────

def label_config(player: str, depth: int) -> dict:
    with Stockfish() as sf:
        version, binary = sf.version, sha256(sf.binary.resolve())
    return {
        "player": player, "depth": depth, "shallow": SHALLOW, "features": list(FEATURES), "shard": SHARD,
        "stockfish": version, "stockfish_sha256": binary,
        "inputs": {split: sha256(data_dir(player) / f"{split}.jsonl") for split in SPLITS},
    }


def check_config(folder: Path, config: dict) -> None:
    path = folder / "config.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        different = sorted(key for key in config.keys() | saved.keys() if config.get(key) != saved.get(key))
        if different:
            raise ValueError(f"{path}의 설정이 지금과 다르다: {different}. 새로 하려면 폴더를 비운다")
    else:
        folder.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")


def label(player: str, depth: int, workers: int, out: Path, limit: int | None = None) -> None:
    """조각을 만든다. limit은 시험용으로 split마다 앞의 국면만 쓴다."""
    folder = out / player
    check_config(folder, {**label_config(player, depth), "limit": limit})
    known: dict[str, np.ndarray] = {}  # FEN이 완전히 같은 국면은 한 번만 탐색한다 (같은 입력이면 같은 값이다)
    with make_pool(workers) as pool:
        for split in SPLITS:
            fens = read_fens(player, split)[:limit]
            for number, first in enumerate(range(0, len(fens), SHARD)):
                path = folder / f"{split}_{number:04d}.npz"
                part = fens[first:first + SHARD]
                if path.exists():
                    with np.load(path) as shard:
                        known.update(zip(part, np.split(shard["f"], shard["offsets"][1:-1])))
                    continue
                start = time.time()
                todo = [fen for fen in dict.fromkeys(part) if fen not in known]
                known.update(zip(todo, pool.imap(position_rows, [(fen, depth) for fen in todo], chunksize=4)))
                rows = [known[fen] for fen in part]
                offsets = np.concatenate([[0], np.cumsum([len(row) for row in rows])])
                actions = np.concatenate([actions_of(fen) for fen in part])
                save_atomic(path, offsets=offsets, actions=actions.astype(np.int16), f=np.concatenate(rows))
                seconds = time.time() - start
                print(f"{player} {split} 조각 {number} ({len(part)}국면 중 새 국면 {len(todo)}, {offsets[-1]}수, "
                      f"{seconds:.0f}초)", flush=True)


def merge(player: str, out: Path, target: Path | None = None, base_cache: Path | None = None) -> Path:
    """조각을 합치고 q 캐시와 대조해 features.npz를 쓴다."""
    folder = out / player
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    base_cache = base_cache or data_dir(player) / "base_q_136M.npz"
    arrays = {}
    with np.load(base_cache) as cache:
        for split in SPLITS:
            count = len(cache[f"{split}_offsets"]) - 1
            if config.get("limit"):
                count = min(count, config["limit"])
            parts, sizes = [], []
            for number in range(-(-count // SHARD)):
                path = folder / f"{split}_{number:04d}.npz"
                if not path.exists():
                    raise FileNotFoundError(f"{path}가 없다. label을 끝까지 돌린다")
                with np.load(path) as shard:
                    parts.append((shard["actions"], shard["f"]))
                    sizes.append(np.diff(shard["offsets"]))
            offsets = np.concatenate([[0], np.cumsum(np.concatenate(sizes))]).astype(np.int64)
            actions = np.concatenate([part[0] for part in parts]).astype(np.int64)
            f = np.concatenate([part[1] for part in parts])
            if not np.array_equal(offsets, cache[f"{split}_offsets"][:count + 1]):
                raise ValueError(f"{player} {split}: 국면별 합법수 개수가 q 캐시와 다르다")
            if not np.array_equal(actions, cache[f"{split}_actions"][:offsets[-1]]):
                raise ValueError(f"{player} {split}: 합법수 순서가 q 캐시와 다르다")
            if f.shape != (len(actions), len(FEATURES)) or not np.isfinite(f).all():
                raise ValueError(f"{player} {split}: 특성의 모양이 다르거나 유한하지 않은 값이 있다")
            arrays |= {f"{split}_offsets": offsets, f"{split}_actions": actions.astype(np.int16),
                       f"{split}_f": f.astype(np.float32)}
    target = target or data_dir(player) / "features.npz"
    save_atomic(target, **arrays, config=np.array(json.dumps(config, ensure_ascii=False)))
    print(f"{player}: {target} ({len(arrays['train_f'])} + {len(arrays['val_f'])}수, SHA-256 {sha256(target)})")
    return target


# ── pilot ────────────────────────────────────────────

def ranks(values: np.ndarray) -> np.ndarray:
    """평균 순위 (동률은 평균)."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    return ((ends - counts + 1 + ends) / 2)[inverse]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def choose_depth(correlations: dict[int, list[float]], hours: dict[int, float]) -> int | None:
    """세 기사 모두 상관 ≥ 0.9이고 전체 시간 ≤ 48시간인 가장 작은 깊이. 없으면 None (구현 계획서 단계 2)."""
    for depth in sorted(correlations):
        if min(correlations[depth]) >= MIN_SPEARMAN and hours[depth] <= MAX_HOURS:
            return depth
    return None


def pilot(workers: list[int], out: Path, positions: int = 100, check_moves: int = 300) -> dict:
    depths = (SHALLOW, *PILOT_DEPTHS, PILOT_REFERENCE)
    sample = {}
    for player in PLAYERS:
        fens = read_fens(player, "train")
        picks = np.sort(np.random.default_rng(0).choice(len(fens), min(positions, len(fens)), replace=False))
        sample[player] = [fens[i] for i in picks]
    everything = [fen for fens in sample.values() for fen in fens]
    result = {"depths": list(depths), "workers": workers, "positions_per_player": positions, "cpus": os.cpu_count()}

    with make_pool(max(workers)) as pool:
        print("1) 상관: 기준 깊이 탐색의 중간 값", flush=True)
        correlations = {depth: [] for depth in PILOT_DEPTHS}
        stats = {}
        for player, fens in sample.items():
            rows = [row for position in pool.imap(position_wins, [(fen, depths) for fen in fens], chunksize=2)
                    for row in position]
            terminal = sum(row is None for row in rows)
            wins = {depth: np.array([row[depth] for row in rows if row is not None]) for depth in depths}
            c = {depth: np.abs(wins[depth] - wins[SHALLOW]) for depth in depths[1:]}
            for depth in PILOT_DEPTHS:
                correlations[depth].append(spearman(c[depth], c[PILOT_REFERENCE]))
            stats[player] = {"moves": len(rows), "terminal": terminal,
                             "c_mean": {str(d): float(v.mean()) for d, v in c.items()},
                             "spearman": {str(d): correlations[d][-1] for d in PILOT_DEPTHS}}
            print(f"   {player}: {stats[player]}", flush=True)

    print("2) 중간 깊이 값 = 따로 탐색한 값", flush=True)
    different = {depth: 0 for depth in depths}
    compared = 0
    with Stockfish() as sf:
        from src.match.stockfish import win_prob
        for player, fens in sample.items():
            budget = check_moves // len(sample)
            for fen in fens:
                board = chess.Board(fen)
                mover = board.turn
                for move, wins in zip(ordered_legal_moves(board), move_depth_wins(sf, fen, depths)):
                    if budget <= 0:
                        break
                    if wins is None:
                        continue
                    budget -= 1
                    compared += 1
                    board.push(move)
                    for depth in depths:
                        different[depth] += win_prob(sf.evaluate(board, depth)[1], mover) != wins[depth]
                    board.pop()
                if budget <= 0:
                    break
    print(f"   {compared}수 비교, 다른 값 {different}", flush=True)

    print("3) 속도 (label과 같은 계산)", flush=True)
    speed, moves = {}, sum(len(actions_of(fen)) for fen in everything)
    for count in workers:
        with make_pool(count) as pool:
            pool.map(position_rows, [(chess.STARTING_FEN, 2)] * count, chunksize=1)  # 엔진을 띄워 둔다
            for depth in PILOT_DEPTHS:
                # 프로세스 1개는 오래 걸리므로 100국면만 쓴다
                part = everything if count > 1 else everything[::max(1, len(everything) // 100)]
                size = moves if count > 1 else sum(len(actions_of(fen)) for fen in part)
                start = time.time()
                for _ in pool.imap(position_rows, [(fen, depth) for fen in part], chunksize=2):
                    pass
                per_move = (time.time() - start) / size
                speed[f"{count}:{depth}"] = {"ms_per_move": 1000 * per_move, "hours_total": per_move * TOTAL_MOVES / 3600}
                print(f"   프로세스 {count}, 깊이 {depth}: {1000 * per_move:.2f} ms/수, "
                      f"전체 {per_move * TOTAL_MOVES / 3600:.1f}시간", flush=True)

    hours = {depth: min(speed[f"{count}:{depth}"]["hours_total"] for count in workers) for depth in PILOT_DEPTHS}
    chosen = choose_depth(correlations, hours)
    result |= {"players": stats, "compared": compared, "different": {str(k): v for k, v in different.items()},
               "speed": speed, "hours": {str(k): v for k, v in hours.items()}, "chosen_depth": chosen}
    out.mkdir(parents=True, exist_ok=True)
    (out / "pilot.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"== 규칙으로 고른 깊이: {chosen} (상관 {MIN_SPEARMAN} 이상, {MAX_HOURS:.0f}시간 이하)")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("pilot")
    p.add_argument("--workers", type=int, nargs="+", default=[1, 4, os.cpu_count() or 4])
    p.add_argument("--positions", type=int, default=100)
    p.add_argument("--check-moves", type=int, default=300)
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "style" / "pilot")
    for name in ("label", "merge"):
        p = commands.add_parser(name)
        p.add_argument("--player", choices=PLAYERS, required=True)
        p.add_argument("--out", type=Path, default=ROOT / "runs" / "style" / "shards")
        if name == "label":
            p.add_argument("--depth", type=int, required=True)
            p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
            p.add_argument("--limit", type=int, default=None, help="시험용: split마다 앞의 국면만")
    args = parser.parse_args()
    if args.command == "pilot":
        pilot(sorted(set(args.workers)), args.out, args.positions, args.check_moves)
    elif args.command == "label":
        label(args.player, args.depth, args.workers, args.out, args.limit)
    else:
        merge(args.player, args.out)


if __name__ == "__main__":
    main()
