"""값싼 새 특성 후보 (Task #20 단계 1)."""

import chess
import numpy as np

from src.model.actions import ordered_legal_moves
from src.style import candidates as c
from src.style import fit
from tests.test_style_fit import synthetic


def values(fen, uci):
    board = chess.Board(fen)
    got = dict(zip(c.CANDIDATES, c.move_candidates(board, chess.Move.from_uci(uci))))
    assert board.fen() == fen
    return got


def test_pawn_and_mobility_by_hand():
    got = values(chess.STARTING_FEN, "e2e4")
    # 흑의 첫 수는 20개. 백: 폰 8개의 대각 공격 14칸, 나이트 b1 2칸·g1 3칸(e2가 비었다), 비숍 f1 5칸, 퀸 4칸, 킹 1칸
    assert got == {"opp_mobility": 20, "own_mobility": 14 + 2 + 3 + 5 + 4 + 1, "check": 0, "pawn_advance": 2,
                   "forward": 0, "retreat": 0}


def test_direction_is_relative_to_the_mover():
    black = "4k3/3r4/8/8/8/8/8/4K3 b - - 0 1"
    assert (values(black, "d7d2")["forward"], values(black, "d7d2")["retreat"]) == (5, 0)
    assert (values(black, "d7d8")["forward"], values(black, "d7d8")["retreat"]) == (0, 1)
    assert values(black, "d7e7")["check"] == 1
    assert values(black, "e8f8")["retreat"] == 0  # 킹은 세지 않는다


def test_rows_follow_cache_order():
    board = chess.Board()
    rows = c.position_candidates(board.fen())
    for move, row in zip(ordered_legal_moves(board), rows):
        assert np.array_equal(row, c.move_candidates(board, move))


def test_halves_split_games_not_positions():
    game = np.repeat(np.arange(10), 5)
    side = c.halves(game)
    assert side.sum() == 25 and all(len(set(side[game == g])) == 1 for g in range(10))


def test_nll_matches_objective():
    sample = synthetic([1.0, 0.3, 0, 0, 0], positions=200)
    theta = np.array([0.9, 0.2, 0.1, 0, 0])
    assert np.isclose(c.nll(theta, sample).mean(), fit.objective(theta, sample)[0])


def test_heldout_gain_finds_real_signal_and_not_noise():
    samples = {"a": synthetic([1, 0.8, 0, 0, 0], positions=3000, games=200, seed=1),
               "b": synthetic([1, -0.8, 0, 0, 0], positions=3000, games=200, seed=2)}
    base, _ = c.heldout(samples, [0])
    real, other = c.heldout(samples, [0, 1])
    noise, _ = c.heldout(samples, [0, 2, 3])
    for p, q in (("a", "b"), ("b", "a")):
        assert (base[p] - real[p]).mean() > 0.05
        assert (base[p] - noise[p]).mean() < 0.003
        assert (other[p][q] - real[p]).mean() > 0.1


def test_refit_b_recovers_scale_and_keeps_features():
    sample = synthetic([1.5, 0.4, 0, 0, 0], positions=20000)
    theta = c.refit_b(np.array([0.7, 0.4, 0, 0, 0]), sample)
    assert np.isclose(theta[0], 1.5, atol=0.05) and np.array_equal(theta[1:], [0.4, 0, 0, 0])
    grid = [c.nll(np.concatenate([[theta[0] + d], theta[1:]]), sample).mean() for d in (-0.01, 0, 0.01)]
    assert grid[1] < min(grid[0], grid[2])


def test_difference_in_b_alone_is_not_player_specific():
    samples = {"a": synthetic([0.6, 0.3, 0, 0, 0], positions=4000, seed=1),
               "b": synthetic([1.4, 0.3, 0, 0, 0], positions=4000, seed=2)}
    own, other = c.heldout(samples, [0, 1])
    assert abs((other["a"]["b"] - own["a"]).mean()) < 0.003
