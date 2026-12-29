"""Minimax with alpha-beta pruning for 8x8 Connect Four."""

import random
import time
from functools import lru_cache

from game import EMPTY, WINDOWS, is_terminal, legal_actions, result, utility

MOVE_ORDER = [3, 4, 2, 5, 1, 6, 0, 7]
DIFFICULTY = {
    # depth, time limit in seconds, chance of a non-best move
    "easy": (2, 0.5, 0.25),
    "medium": (4, 1.0, 0.0),
    "hard": (6, 2.0, 0.0),
}


def heuristic(state, player):
    """Score a non-terminal state from player's perspective."""
    board, _turn = state
    return _heuristic_board(board, player)


@lru_cache(maxsize=200_000)
def _heuristic_board(board, player):
    opponent = 3 - player
    score = 0
    # Central columns take part in more possible lines.
    for col, weight in enumerate([1, 2, 3, 5, 5, 3, 2, 1]):
        score += weight * board[col].count(player)
        score -= weight * board[col].count(opponent)
    for cells in WINDOWS:
        window = [board[c][r] for c, r in cells]
        mine = window.count(player)
        theirs = window.count(opponent)
        empty = window.count(EMPTY)
        # Weight rationale: a completed four dominates everything
        # (100_000). An open three is one move from winning, so it is
        # worth far more than an open two (120 vs 12, a factor of ten,
        # because a two still needs two more moves and can be blocked
        # twice). The opponent's open three is weighted slightly higher
        # (140) than our own (120) so blocking an immediate threat is
        # preferred over building an equivalent threat of our own.
        if mine == 4:
            score += 100_000
        elif mine == 3 and empty == 1:
            score += 120
        elif mine == 2 and empty == 2:
            score += 12
        if theirs == 4:
            score -= 100_000
        elif theirs == 3 and empty == 1:
            score -= 140
        elif theirs == 2 and empty == 2:
            score -= 12
    return score


class SearchStats:
    def __init__(self):
        self.nodes = 0
        self.seconds = 0.0
        self.depth_reached = 0
        self.timed_out = False


def _minimax(state, depth, alpha, beta, player, stats, deadline):
    stats.nodes += 1
    if is_terminal(state):
        return utility(state, player) * 1_000_000
    if depth == 0:
        return heuristic(state, player)
    if stats.nodes % 128 == 0 and time.monotonic() >= deadline:
        stats.timed_out = True
        return heuristic(state, player)
    _board, turn = state
    legal = set(legal_actions(state))
    actions = [a for a in MOVE_ORDER if a in legal]
    if turn == player:
        value = float("-inf")
        for action in actions:
            value = max(
                value,
                _minimax(result(state, action), depth - 1, alpha, beta, player, stats, deadline),
            )
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        return value
    value = float("inf")
    for action in actions:
        value = min(
            value,
            _minimax(result(state, action), depth - 1, alpha, beta, player, stats, deadline),
        )
        beta = min(beta, value)
        if alpha >= beta:
            break
    return value


def choose_move(state, difficulty="medium", rng=None):
    """Return (column, stats) for the player to move."""
    rng = rng or random
    max_depth, time_limit, blunder_chance = DIFFICULTY[difficulty]
    _board, player = state
    legal = set(legal_actions(state))
    actions = [a for a in MOVE_ORDER if a in legal]
    if not actions:
        raise ValueError("No legal moves")
    stats = SearchStats()
    start = time.monotonic()
    deadline = start + time_limit
    best_action = actions[0]
    # Iterative deepening: keep the best move from the last completed depth.
    for depth in range(1, max_depth + 1):
        scored = []
        for action in actions:
            if stats.timed_out:
                break
            value = _minimax(
                result(state, action), depth - 1,
                float("-inf"), float("inf"), player, stats, deadline,
            )
            scored.append((value, action))
        if stats.timed_out and depth > 1:
            # Discard the unfinished depth; keep the last completed one.
            break
        scored.sort(reverse=True)
        best_action = scored[0][1]
        stats.depth_reached = depth
        actions = [action for _value, action in scored]
        # Do not start a deeper iteration that cannot plausibly finish:
        # each extra depth multiplies the work several times over.
        if time.monotonic() - start > time_limit * 0.2:
            break
    # The blunder chance is applied once per move, after the search has
    # finished, so a level's stated percentage is the real one.
    if blunder_chance and len(scored) > 1 and rng.random() < blunder_chance:
        best_action = rng.choice(scored[1:])[1]
    stats.seconds = time.monotonic() - start
    return best_action, stats


def choose_move_at_depth(state, depth, time_limit=10.0):
    """Best move searching exactly `depth` plies (for fixed-position
    comparisons at the same depth across settings)."""
    _board, player = state
    legal = set(legal_actions(state))
    actions = [a for a in MOVE_ORDER if a in legal]
    if not actions:
        raise ValueError("No legal moves")
    stats = SearchStats()
    start = time.monotonic()
    deadline = start + time_limit
    scored = [
        (_minimax(result(state, action), depth - 1,
                  float("-inf"), float("inf"), player, stats, deadline), action)
        for action in actions
    ]
    scored.sort(reverse=True)
    stats.depth_reached = depth
    stats.seconds = time.monotonic() - start
    return scored[0][1], stats
