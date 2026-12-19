"""보조 A4 국면 유형별 일치, A7 대국 통계 (기준 문서 3.2절, Task #19). 모두 탐색적이며 판정에 쓰지 않는다.

    python -m src.eval.extra --adapters R4,R10,R6 --match runs/gpu/match --out runs/eval/task19/star/extra.json

- A4: ply 구간 × 베이스 1순위 수의 복잡도 3등분(자기 val 안의 삼분위)마다 top1 차이 (어댑터 − 베이스)
- A7: C1·C2 대국의 길이, 승·무·패, 종료 이유와 평가 대상이 둔 수의 잡기·체크 비율.
  기사의 실제 수는 val(ply ≥ 8)의 잡기·체크 비율을 나란히 둔다. 상대와 대국 조건이 달라 직접 비교하지 않는다
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import chess
import chess.pgn
import numpy as np

from src.eval import games, metrics, stats
from src.eval.fingerprint import raw_complexity
from src.eval.metrics import segment_argmax
from src.players import PLAYERS
from src.style.b6 import DUMP_DIR, ROOT, StyleDump, load

NAMES = tuple(PLAYERS)
OPENING_PLY = 8


def a4(data: StyleDump, player: int, adapter: str, complexity: np.ndarray, n_boot: int = stats.N_BOOT) -> dict:
    own = data.player == player
    group, n = data.games(own)
    weights = stats.resample_weights(n, n_boot, np.random.default_rng(stats.SEED))
    choice = {m: segment_argmax(data.log_pi[m], data.offsets) for m in ("base", adapter)}
    delta = ((choice[adapter] == data.target).astype(float) - (choice["base"] == data.target))[own]
    c = complexity[data.offsets[:-1] + choice["base"]][own]
    ply = data.ply[own]
    cuts = np.quantile(c, [1 / 3, 2 / 3])
    level = np.searchsorted(cuts, c, side="left")  # 0 낮음, 1 중간, 2 높음 (같은 값은 같은 칸)
    cells = []
    for low, high in metrics.PLY_BINS:
        in_bin = (ply >= low) & (ply < (high if high is not None else np.inf))
        for k, label in enumerate(("낮음", "중간", "높음")):
            mask = (in_bin & (level == k)).astype(float)
            if mask.any():
                iv = stats.ratio_ci(stats.group_sums(delta * mask, group, n), stats.group_sums(mask, group, n), weights)
                cells.append({"ply": [low, high], "complexity": label, "positions": int(mask.sum()), **iv.as_dict()})
    return {"cuts": cuts.tolist(), "cells": cells}


def move_rates(moves) -> dict:
    """(보드, 수) 목록 → 수의 개수와 잡기·체크 비율."""
    count = captures = checks = 0
    for board, move in moves:
        count += 1
        captures += board.is_capture(move)
        checks += board.gives_check(move)
    return {"moves": count, "capture": captures / max(count, 1), "check": checks / max(count, 1)}


def a7(folder: Path) -> dict:
    _, rows = games.read_dir(folder)
    _, pairs = games.pair_scores(rows)

    def model_moves():
        with open(Path(folder) / "games.pgn", encoding="utf-8") as pgn:
            while (game := chess.pgn.read_game(pgn)) is not None:
                color = chess.WHITE if game.headers["ModelColor"] == "white" else chess.BLACK
                board = game.board()
                for move in game.mainline_moves():
                    if board.turn == color:
                        yield board, move
                    board.push(move)

    return {**games.score_summary(rows, pairs), "model": move_rates(model_moves())}


def actual_rates(player: str, data_root: Path = ROOT / "data" / "processed") -> dict:
    def moves():
        with open(Path(data_root) / player / "val.jsonl", encoding="utf-8") as lines:
            for line in lines:
                row = json.loads(line)
                if row["ply"] >= OPENING_PLY:
                    yield chess.Board(row["fen"]), chess.Move.from_uci(row["move"])
    return move_rates(moves())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dump", type=Path, default=DUMP_DIR)
    parser.add_argument("--adapters", required=True, help="탈,카르포프,스미슬로프 순")
    parser.add_argument("--match", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=stats.N_BOOT)
    args = parser.parse_args(argv)
    adapters = dict(zip(NAMES, args.adapters.split(","), strict=True))
    data = load(list(adapters.values()), args.dump)
    c = raw_complexity(data)
    result = {"adapters": adapters,
              "A4": {name: a4(data, p, adapters[name], c, args.n_boot) for p, name in enumerate(NAMES)},
              "A7": {f"{kind}_{m}": a7(args.match / f"{kind}_{m}")
                     for kind, models in (("C1", adapters.values()), ("C2", ["base", *adapters.values()])) for m in models},
              "A7_actual": {name: actual_rates(name) for name in NAMES}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result["A7"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
