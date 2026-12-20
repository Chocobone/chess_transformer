"""Stockfish가 필요 없는 새 특성 후보의 설명력 (Task #20 단계 1, 진단만 한다).

    python -m src.style.candidates --workers 14

모두 수를 두는 쪽 기준이며, 수를 둔 뒤의 국면에서 잰다.

opp_mobility   상대의 합법수 개수 (카르포프의 "질식"은 이 값이 작은 쪽이다)
own_mobility   내 말이 공격하는 칸 중 내 말이 없는 칸의 수 (말마다 세어 더한다)
check          체크면 1
pawn_advance   폰이 나아간 칸 수
forward        폰과 킹이 아닌 말이 상대 쪽으로 나아간 칸 수 (뒤로 가면 0)
retreat        폰과 킹이 아닌 말이 물러난 칸 수

설명력: 대국을 반으로 나눠 한쪽에서 조건부 로지스틱 (log π_베이스 + 특성)을 적합하고 다른 쪽에서 국면당 로그우도 개선을
잰다 (두 방향 평균). 표본은 w_p와 같이 train의 ply ≥ 20, 합법수 2개 이상이다. val은 읽지 않는다.
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import chess
import numpy as np

from src.eval import stats
from src.model.actions import ordered_legal_moves
from src.players import PLAYERS
from src.style import fit
from src.style.features import FEATURES

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "runs" / "style" / "candidates20.json"
CACHE_PATH = ROOT / "runs" / "style" / "candidates20.npz"
CANDIDATES = ("opp_mobility", "own_mobility", "check", "pawn_advance", "forward", "retreat")
SPLIT_SEED = 0


def own_mobility(board: chess.Board, color: chess.Color) -> int:
    own = board.occupied_co[color]
    return sum(chess.popcount(board.attacks_mask(square) & ~own) for square in chess.scan_forward(own))


def move_candidates(board: chess.Board, move: chess.Move) -> tuple[int, ...]:
    """board는 부르기 전 상태로 돌려놓는다."""
    mover = board.turn
    piece = board.piece_type_at(move.from_square)
    step = chess.square_rank(move.to_square) - chess.square_rank(move.from_square)
    step = step if mover == chess.WHITE else -step
    officer = piece not in (chess.PAWN, chess.KING)
    board.push(move)
    try:
        mobility = own_mobility(board, mover)
        return (board.legal_moves.count(), mobility, int(board.is_check()), step if piece == chess.PAWN else 0,
                max(step, 0) if officer else 0, max(-step, 0) if officer else 0)
    finally:
        board.pop()


def position_candidates(fen: str) -> np.ndarray:
    """모든 합법수의 후보 값 [합법수, 6]. 순서는 q 캐시와 같다."""
    board = chess.Board(fen)
    return np.array([move_candidates(board, move) for move in ordered_legal_moves(board)], dtype=np.float32)


def compute(player: str, workers: int) -> np.ndarray:
    """study 표본(ply ≥ 20, 합법수 2개 이상)의 후보 값 [M, 6]."""
    with open(ROOT / "data" / "processed" / player / "train.jsonl", encoding="utf-8") as lines:
        fens = [r["fen"] for r in map(json.loads, lines) if r["ply"] >= fit.MIN_PLY]
    with Pool(workers) as pool:
        parts = pool.map(position_candidates, fens, chunksize=200)
    return np.concatenate([part for part in parts if len(part) >= 2])


def standardize(per_player: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """세 기사 같은 비중의 z-score (norm.py와 같은 식)."""
    mu = np.mean([f.mean(axis=0) for f in per_player.values()], axis=0)
    sigma = np.sqrt(np.mean([((f - mu) ** 2).mean(axis=0) for f in per_player.values()], axis=0))
    return {p: (f.astype(np.float64) - mu) / sigma for p, f in per_player.items()}


def columns(sample: fit.Sample, keep: list[int]) -> fit.Sample:
    return fit.Sample(sample.x[:, keep], sample.offsets, sample.target, sample.game, sample.ply)


def nll(theta: np.ndarray, sample: fit.Sample) -> np.ndarray:
    """국면별 음의 로그우도 [N]."""
    starts = sample.offsets[:-1]
    owner = np.repeat(np.arange(len(starts)), np.diff(sample.offsets))
    z = sample.x @ theta
    top = np.maximum.reduceat(z, starts)
    return np.log(np.add.reduceat(np.exp(z - top[owner]), starts)) + top - z[starts + sample.target]


def refit_b(theta: np.ndarray, sample: fit.Sample, tol: float = 1e-8) -> np.ndarray:
    """특성 계수는 theta 그대로 두고 b만 sample에 다시 맞춘다 (1차원 뉴턴법)."""
    starts = sample.offsets[:-1]
    owner = np.repeat(np.arange(len(starts)), np.diff(sample.offsets))
    x, offset, chosen = sample.x[:, 0], sample.x[:, 1:] @ theta[1:], starts + sample.target

    def evaluate(b: float) -> tuple[float, float, float]:
        z = b * x + offset
        top = np.maximum.reduceat(z, starts)
        e = np.exp(z - top[owner])
        total = np.add.reduceat(e, starts)
        p = e / total[owner]
        mean = np.add.reduceat(p * x, starts)
        return ((np.log(total) + top - z[chosen]).mean(), (mean - x[chosen]).mean(),
                (np.add.reduceat(p * x * x, starts) - mean**2).mean())

    b = float(theta[0])
    value, grad, curvature = evaluate(b)
    for _ in range(30):
        if abs(grad) <= tol:
            return np.concatenate([[b], theta[1:]])
        step = grad / curvature
        # 시작점이 멀면 뉴턴 단계가 지나치므로 손실이 줄 때까지 반으로 줄인다 (반올림 오차만큼은 허용한다)
        while (new := evaluate(b - step))[0] > value + 1e-12 * max(1.0, abs(value)):
            step /= 2
        b, (value, grad, curvature) = b - step, new
    raise RuntimeError(f"b가 수렴하지 않았다 (기울기 {grad:.3e})")


def halves(game: np.ndarray, seed: int = SPLIT_SEED) -> np.ndarray:
    """국면별로 그 대국이 앞쪽 반에 들면 True."""
    games, index = np.unique(game, return_inverse=True)
    side = np.zeros(len(games), bool)
    side[np.random.default_rng(seed).permutation(len(games))[:len(games) // 2]] = True
    return side[index]


def heldout(samples: dict[str, fit.Sample], keep: list[int]) -> tuple[dict, dict]:
    """(기사별 [N] 자기 계수의 nll, 기사별 다른 기사 계수의 nll). 둘 다 적합에 쓰지 않은 대국에서 잰다.

    다른 기사의 계수를 쓸 때 b는 자기 쪽 적합용 대국에 다시 맞춘다. 그대로 두면 베이스를 얼마나 따르는지의 차이(b)가
    특성의 차이에 섞인다.
    """
    subset = {p: columns(s, keep) for p, s in samples.items()}
    side = {p: halves(s.game) for p, s in samples.items()}
    theta = {(p, part): fit.fit(s.select(side[p] == part))[0] for p, s in subset.items() for part in (True, False)}
    own, other = {}, {}
    for p, s in subset.items():
        own[p] = np.empty(s.num_positions)
        other[p] = {q: np.empty(s.num_positions) for q in samples if q != p}
        for part in (True, False):
            rows = side[p] != part
            test, train = s.select(rows), s.select(~rows)
            own[p][rows] = nll(theta[p, part], test)
            for q in other[p]:
                other[p][q][rows] = nll(refit_b(theta[q, part], train), test)
    return own, other


def mean_interval(values: np.ndarray, game: np.ndarray, n_boot: int) -> dict:
    index, n = stats.group_index(game)
    weights = stats.resample_weights(n, n_boot)
    return stats.ratio_ci(stats.group_sums(values, index, n), np.bincount(index, minlength=n), weights).as_dict()


def run(samples: dict[str, fit.Sample], n_boot: int = 2000) -> dict:
    """samples의 x 열: log π_베이스, 기존 특성 4개, 후보 6개."""
    old = list(range(1, 1 + len(FEATURES)))
    new = list(range(1 + len(FEATURES), 1 + len(FEATURES) + len(CANDIDATES)))
    sets = {"기존 4개": old, "후보 6개": new, "모두": old + new,
            **{f"기존 + {name}": [*old, k] for name, k in zip(CANDIDATES, new)}}
    base, _ = heldout(samples, [0])
    out = {"gain": {}, "specific": {}}
    for label, keep in sets.items():
        own, other = heldout(samples, [0, *keep])
        out["gain"][label] = {p: mean_interval(base[p] - own[p], s.game, n_boot) for p, s in samples.items()}
        if label in ("기존 4개", "후보 6개", "모두"):
            out["specific"][label] = {p: {q: mean_interval(value - own[p], samples[p].game, n_boot)
                                          for q, value in other[p].items()} for p in samples}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()
    if CACHE_PATH.exists():
        with np.load(CACHE_PATH) as cache:
            if tuple(cache["names"]) != CANDIDATES:
                raise ValueError(f"{CACHE_PATH}: 후보 목록이 다르다. 파일을 지우고 다시 만든다")
            raw = {p: cache[p] for p in PLAYERS}
    else:
        raw = {p: compute(p, args.workers) for p in PLAYERS}
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez(CACHE_PATH, names=np.array(CANDIDATES), **raw)
        print("후보 특성 계산 끝", {p: len(f) for p, f in raw.items()}, flush=True)
    z, samples = standardize(raw), {}
    for p in PLAYERS:
        study = fit.study_sample(fit.read_train(p)[0])
        if len(study.x) != len(z[p]):
            raise ValueError(f"{p}: 후보 특성의 합법수 수가 표본과 다르다")
        samples[p] = fit.Sample(np.column_stack([study.x, z[p]]), study.offsets, study.target, study.game, study.ply)
    result = {"candidates": list(CANDIDATES), "split_seed": SPLIT_SEED, **run(samples)}
    result["beta"] = {p: dict(zip(("b", *FEATURES, *CANDIDATES), fit.fit(s)[0].tolist())) for p, s in samples.items()}
    fit.write_json(args.out, result)
    for label, row in result["gain"].items():
        print(f"{label:<22}" + "  ".join(f"{p} {v['value']:.5f} [{v['low']:.5f}, {v['high']:.5f}]" for p, v in row.items()))
    for label, table in result["specific"].items():
        for p, row in table.items():
            print(f"기사 특이 몫 {label} {p}: " + ", ".join(
                f"{q} {v['value']:+.5f} [{v['low']:+.5f}, {v['high']:+.5f}]" for q, v in row.items()))
    for p, beta in result["beta"].items():
        print(p, {k: round(v, 3) for k, v in beta.items()})


if __name__ == "__main__":
    main()
