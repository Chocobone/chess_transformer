"""값싼 스타일 특성 (Task #16 단계 1)."""

import json
import random
from pathlib import Path

import chess
import numpy as np
import pytest

from src.model.actions import MOVE_TO_ACTION, ordered_legal_moves
from src.style.features import best_capture, king_pressure, move_features, position_features, see

ROOT = Path(__file__).resolve().parents[1]
PIECES = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 1000}


def features(fen: str, uci: str) -> tuple[int, int, int]:
    board = chess.Board(fen)
    move = chess.Move.from_uci(uci)
    assert move in board.legal_moves, (fen, uci)
    return move_features(board, move)


def random_boards(count: int, seed: int = 0) -> list[chess.Board]:
    rng = random.Random(seed)
    boards = []
    while len(boards) < count:
        board = chess.Board()
        for _ in range(rng.randrange(4, 90)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
        if any(board.legal_moves):
            boards.append(board)
    return boards


# ── SEE ──────────────────────────────────────────────

@pytest.mark.parametrize("fen, uci, expected", [
    ("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5", 1),        # 지켜지지 않은 폰
    ("4k3/8/4p3/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5", 0),      # 폰 교환
    ("4k3/8/4p3/3p4/8/8/8/3QK3 w - - 0 1", "d1d5", -8),      # 지켜진 폰을 퀸으로 잡음
    ("3rk3/8/8/3p4/8/8/3R4/3RK3 w - - 0 1", "d2d5", 1),      # 뒤의 룩이 받쳐, 되잡으면 상대가 손해
    ("3rk3/3r4/8/3p4/8/8/3R4/3RK3 w - - 0 1", "d2d5", -4),   # 지키는 룩이 둘이다
    ("8/8/8/3k4/4p3/8/8/4RK2 w - - 0 1", "e1e4", -4),        # 킹이 되잡는다
    ("8/8/8/3k4/4p3/8/4R3/4RK2 w - - 0 1", "e2e4", 1),       # 받쳐져 있어 킹이 되잡지 못한다
    ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6", 1),        # 앙파상
    ("4k3/2p5/8/3pP3/8/8/8/3RK3 w - d6 0 1", "e5d6", 1),    # 앙파상으로 열린 파일의 룩이 받친다
    ("3rk3/2P5/8/8/8/8/8/4K3 w - - 0 1", "c7d8q", 4),        # 잡으며 승진, 킹이 퀸을 되잡음 (5 + 8 − 9)
])
def test_see(fen, uci, expected):
    board = chess.Board(fen)
    move = chess.Move.from_uci(uci)
    assert move in board.legal_moves
    assert see(board, move) == expected
    assert board.fen() == chess.Board(fen).fen()


def clean_exchange(board: chess.Board, move: chess.Move) -> bool:
    """SEE가 무시하는 것(핀, 체크, 승진 칸)이 없는 잡기인지."""
    if chess.square_rank(move.to_square) in (0, 7) or board.is_check():
        return False
    for color in chess.COLORS:
        if any(board.is_pinned(color, square) for square in chess.SquareSet(board.occupied_co[color])):
            return False
    board.push(move)
    checks = board.is_check()
    board.pop()
    return not checks


def exhaustive(board: chess.Board, move: chess.Move) -> int:
    """같은 칸의 합법 잡기만 두는 전수 탐색."""
    gain = 1 if board.is_en_passant(move) else PIECES[board.piece_type_at(move.to_square)]
    board.push(move)
    replies = list(board.generate_legal_moves(to_mask=chess.BB_SQUARES[move.to_square]))
    best = max((exhaustive(board, reply) for reply in replies), default=0)
    board.pop()
    return gain - max(0, best)


def test_see_matches_exhaustive_exchange():
    compared, different = 0, []
    for board in random_boards(600):
        for move in board.generate_legal_captures():
            if clean_exchange(board, move):
                compared += 1
                if see(board, move) != exhaustive(board, move):
                    different.append((board.fen(), move.uci()))
    assert compared > 300
    # 교환 도중 새로 생기는 핀과 체크는 SEE가 무시하므로 드물게 다르다
    assert len(different) / compared < 0.02, (compared, different[:5])


# ── 성분 ─────────────────────────────────────────────

def test_material_capture_sacrifice_and_quiet():
    assert features("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5")[0] == 1            # 공짜 폰
    assert features("4k3/8/4p3/3p4/8/2N5/8/4K3 w - - 0 1", "c3d5")[0] == 1 - 3      # 지켜진 폰을 나이트로
    assert features("4k3/8/4p3/8/8/2N5/8/4K3 w - - 0 1", "c3d5")[0] == -3           # 나이트를 폰에 던짐
    assert features(chess.STARTING_FEN, "e2e4")[0] == 0


def test_material_promotion():
    assert features("8/2P1k3/8/8/8/8/8/4K3 w - - 0 1", "c7c8q")[0] == 8             # 잡히지 않는 승진
    assert features("8/2Pk4/8/8/8/8/8/4K3 w - - 0 1", "c7c8q")[0] == 8 - 9          # 킹이 잡는다


def test_king_attack_change():
    fen = "6k1/8/8/8/8/8/8/R3K3 w - - 0 1"
    assert king_pressure(chess.Board(fen), chess.WHITE) == 0
    assert features(fen, "a1a7")[1] == 3  # f7, g7, h7
    # 이미 공격하던 칸은 빼고 변화만 센다: 룩이 7번 랭크에서 8번 랭크로 (3 → 2)
    assert features("6k1/R7/8/8/8/8/8/4K3 w - - 0 1", "a7a8")[1] == 2 - 3
    assert features(fen, "a1a8")[1] == 2  # f8, g8 (킹에 막혀 h8에는 닿지 않는다)


def test_simplify():
    assert features("4k3/8/4p3/3n4/8/2N5/8/4K3 w - - 0 1", "c3d5")[2] == 3          # 되잡히는 나이트 교환
    assert features("4k3/8/8/3n4/8/2N5/8/4K3 w - - 0 1", "c3d5")[2] == 0            # 되잡히지 않음
    assert features("4k3/8/4p3/3p4/8/8/8/3QK3 w - - 0 1", "d1d5")[2] == 1           # 퀸과 폰: 작은 쪽
    assert features("4k3/8/4p3/3n4/8/2N5/8/4RK2 w - - 0 1", "c3d5")[2] == 0         # 되잡을 폰이 핀이다
    assert features(chess.STARTING_FEN, "g1f3")[2] == 0


def test_castling_is_not_a_capture():
    assert features("4k3/8/8/8/8/8/8/4K2R w K - 0 1", "e1g1")[::2] == (0, 0)


def test_terminal_next_position():
    assert features("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", "f7g7")[0] == 0  # 체크메이트: 상대의 합법수가 없다


def test_color_symmetry_and_board_restored():
    for board in random_boards(40, seed=1):
        mirror, fen = board.mirror(), board.fen()
        for move in list(board.legal_moves):
            flipped = chess.Move(chess.square_mirror(move.from_square), chess.square_mirror(move.to_square),
                                 move.promotion)
            assert move_features(board, move) == move_features(mirror, flipped)
        assert board.fen() == fen


def test_best_capture_never_negative():
    assert all(best_capture(board) >= 0 for board in random_boards(60, seed=2))


def test_order_matches_actions():
    for board in random_boards(20, seed=3):
        rows = position_features(board.fen())
        moves = ordered_legal_moves(board)
        assert rows.shape == (len(moves), 3) and rows.dtype == np.float32
        for row, move in zip(rows, moves):
            assert tuple(row) == move_features(board, move)


@pytest.mark.parametrize("player", ["tal", "karpov", "smyslov"])
def test_order_matches_q_cache(player):
    folder = ROOT / "data" / "processed" / player
    if not (folder / "base_q_136M.npz").exists():
        pytest.skip("q 캐시가 없다")
    with np.load(folder / "base_q_136M.npz") as cache:
        offsets, actions = cache["val_offsets"], cache["val_actions"]
    with open(folder / "val.jsonl", encoding="utf-8") as f:
        fens = [json.loads(line)["fen"] for line in f]
    for i in random.Random(0).sample(range(len(fens)), 20):
        moves = ordered_legal_moves(chess.Board(fens[i]))
        assert [MOVE_TO_ACTION[move.uci()] for move in moves] == actions[offsets[i]:offsets[i + 1]].tolist()
        assert len(position_features(fens[i])) == len(moves)
