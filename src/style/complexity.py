"""복잡도 특성 c(s, a) = |V(s', 깊은 깊이) − V(s', 얕은 깊이)| (제안서 4.1, 구현 계획서 task_m100_16_impl.md).

V는 수를 둔 쪽의 승률(`src/match/stockfish.py`의 변환)이다. s'에서 둘 수가 없으면(체크메이트·스테일메이트) c = 0이다.
깊은 탐색 한 번의 반복 심화 중간 결과에서 얕은 값을 얻는다. 해시를 비운 단일 스레드 탐색이라, 깊이 d에서 멈춘 탐색과
값이 같다 (파일럿이 확인한다). 중간 결과가 빠진 깊이는 그 깊이로 따로 탐색한다.
"""

import chess
import chess.engine

from src.match.stockfish import Stockfish, win_prob
from src.model.actions import ordered_legal_moves

SHALLOW = 1


def depth_wins(sf: Stockfish, board: chess.Board, depths: tuple[int, ...], pov: chess.Color) -> dict[int, float]:
    """깊이별 pov 쪽 승률. 가장 깊은 깊이로 한 번만 탐색한다."""
    found: dict[int, chess.engine.PovScore] = {}
    limit = chess.engine.Limit(depth=max(depths))
    with sf.engine.analysis(board, limit, game=sf._new_game()) as analysis:
        for info in analysis:
            # 깊이마다 마지막에 나온 확정 점수를 쓴다 (aspiration 창을 벗어난 상·하한 점수는 뺀다)
            if "score" in info and "depth" in info and not info.get("lowerbound") and not info.get("upperbound"):
                found[info["depth"]] = info["score"]
    return {depth: win_prob(found[depth] if depth in found else sf.evaluate(board, depth)[1], pov) for depth in depths}


def move_depth_wins(sf: Stockfish, fen: str, depths: tuple[int, ...]) -> list[dict[int, float] | None]:
    """국면의 합법수마다 깊이별 승률. 둔 뒤 상대의 합법수가 없으면 None. 순서는 q 캐시와 같다."""
    board = chess.Board(fen)
    mover = board.turn
    rows = []
    for move in ordered_legal_moves(board):
        board.push(move)
        rows.append(depth_wins(sf, board, depths, mover) if any(board.generate_legal_moves()) else None)
        board.pop()
    return rows


def position_complexity(sf: Stockfish, fen: str, depth: int, shallow: int = SHALLOW) -> list[float]:
    """국면의 합법수마다 c."""
    if depth <= shallow:
        raise ValueError(f"깊은 깊이({depth})는 얕은 깊이({shallow})보다 커야 한다")
    return [0.0 if wins is None else abs(wins[depth] - wins[shallow])
            for wins in move_depth_wins(sf, fen, (shallow, depth))]
