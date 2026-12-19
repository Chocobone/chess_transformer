"""값싼 스타일 특성 3개: material, king_attack, simplify (구현 계획서 task_m100_16_impl.md의 식).

모두 수를 두는 쪽 기준이고 정규화 전 값이다. 말 값은 P1 N3 B3 R5 Q9다.

material     (잡은 말 값 + 승진 이득) − L(s'). L은 상대가 s'에서 둘 수 있는 합법 잡기의 정적 교환 평가(SEE)
             최댓값이며, 없거나 음수면 0이다. 희생하는 수는 음수가 된다
king_attack  K(s') − K(s). K는 상대 킹 칸과 이웃 칸(최대 9칸)에 대해 내 말이 공격하는 (말, 칸) 쌍의 수
simplify     잡는 수이고 그 칸을 상대가 합법으로 되잡을 수 있으면 min(잡은 말 값, 둔 말 값), 아니면 0

SEE는 핀과 교환 도중의 승진을 무시하는 정적 근사다. 첫 잡기는 합법수만 쓴다.
"""

import chess
import numpy as np

from src.model.actions import ordered_legal_moves

FEATURES = ("complexity", "material", "king_attack", "simplify")  # f 벡터의 성분 순서 (전체)
CHEAP = FEATURES[1:]  # 이 모듈이 계산하는 성분

# 킹은 교환에서 잃을 수 없는 큰 값이다. 그래서 지켜진 칸을 킹으로 되잡는 교환은 SEE가 고르지 않는다
VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 1000}


def captured_value(board: chess.Board, move: chess.Move) -> int:
    """이 수가 잡는 말의 값 (잡지 않으면 0)."""
    if board.is_en_passant(move):
        return VALUES[chess.PAWN]
    piece = board.piece_type_at(move.to_square)
    return VALUES[piece] if piece else 0


def promotion_gain(move: chess.Move) -> int:
    return VALUES[move.promotion] - VALUES[chess.PAWN] if move.promotion else 0


def see(board: chess.Board, move: chess.Move) -> int:
    """잡는 수 move의 정적 교환 평가: 그 칸에서 양쪽이 가장 싼 말부터 되잡을 때 둔 쪽이 얻는 값."""
    square = move.to_square
    occupied = board.occupied & ~chess.BB_SQUARES[move.from_square]
    if board.is_en_passant(move):
        occupied &= ~chess.BB_SQUARES[chess.square(chess.square_file(square), chess.square_rank(move.from_square))]
    occupied |= chess.BB_SQUARES[square]

    gains = [captured_value(board, move) + promotion_gain(move)]
    on_square = VALUES[move.promotion or board.piece_type_at(move.from_square)]
    side = not board.turn
    while True:
        # 이미 교환에 쓴 말은 occupied에서 빠졌으므로 공격자에서도 뺀다. 그 뒤의 말은 새로 보인다
        attackers = board.attackers_mask(side, square, occupied) & occupied & ~chess.BB_SQUARES[square]
        if not attackers:
            break
        cheapest = min(chess.scan_forward(attackers), key=lambda s: VALUES[board.piece_type_at(s)])
        remaining = occupied & ~chess.BB_SQUARES[cheapest]
        gains.append(on_square - gains[-1])
        on_square = VALUES[board.piece_type_at(cheapest)]
        occupied = remaining
        side = not side

    # 뒤에서부터: 각 쪽은 되잡지 않고 멈출 수 있다 (첫 잡기는 이미 정해진 수다)
    for i in range(len(gains) - 1, 0, -1):
        gains[i - 1] = -max(-gains[i - 1], gains[i])
    return gains[0]


def best_capture(board: chess.Board) -> int:
    """둘 차례 쪽의 합법 잡기 중 SEE 최댓값. 없거나 음수면 0."""
    return max(0, max((see(board, move) for move in board.generate_legal_captures()), default=0))


def king_pressure(board: chess.Board, attacker: chess.Color) -> int:
    """상대 킹 칸과 이웃 칸에 대한 attacker 쪽 (말, 칸) 공격 쌍의 수."""
    king = board.king(not attacker)
    zone = chess.BB_KING_ATTACKS[king] | chess.BB_SQUARES[king]
    return sum(chess.popcount(board.attackers_mask(attacker, square)) for square in chess.scan_forward(zone))


def move_features(board: chess.Board, move: chess.Move, pressure_before: int | None = None) -> tuple[int, int, int]:
    """(material, king_attack, simplify). board는 부르기 전 상태로 돌려놓는다."""
    mover = board.turn
    if pressure_before is None:
        pressure_before = king_pressure(board, mover)
    captured = captured_value(board, move)
    gained = captured + promotion_gain(move)
    moved = VALUES[board.piece_type_at(move.from_square)]

    board.push(move)
    try:
        loss = best_capture(board)
        pressure = king_pressure(board, mover)
        recapturable = captured > 0 and next(
            board.generate_legal_moves(to_mask=chess.BB_SQUARES[move.to_square]), None) is not None
    finally:
        board.pop()
    return gained - loss, pressure - pressure_before, min(captured, moved) if recapturable else 0


def position_features(fen: str) -> np.ndarray:
    """한 국면의 모든 합법수의 값싼 특성 [합법수 개수, 3]. 순서는 q 캐시와 같다 (행동 번호 순)."""
    board = chess.Board(fen)
    before = king_pressure(board, board.turn)
    rows = [move_features(board, move, before) for move in ordered_legal_moves(board)]
    return np.array(rows, dtype=np.float32).reshape(len(rows), len(CHEAP))
