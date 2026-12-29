"""Core rules for 8x8 Connect Four.

State is (board, turn):
- board is a tuple of 8 columns; each column is a tuple of 8 cells,
  bottom cell first. Cell values: 0 empty, 1 player one, 2 player two.
- turn is the player to move (1 or 2).

The five interface functions are initial_state, legal_actions, result,
is_terminal and utility. Interfaces and search code should use only these
(plus heuristic in ai.py) instead of depending on the board layout.
"""

from functools import lru_cache

ROWS = 8
COLS = 8
CONNECT = 4
EMPTY = 0


def _all_windows():
    windows = []
    for col in range(COLS):
        for row in range(ROWS):
            for dc, dr in [(1, 0), (0, 1), (1, 1), (1, -1)]:
                cells = tuple((col + dc * i, row + dr * i) for i in range(CONNECT))
                if all(0 <= c < COLS and 0 <= r < ROWS for c, r in cells):
                    windows.append(cells)
    return tuple(windows)


WINDOWS = _all_windows()


def initial_state():
    board = tuple(tuple(EMPTY for _ in range(ROWS)) for _ in range(COLS))
    return (board, 1)


@lru_cache(maxsize=200_000)
def _winner(board):
    for cells in WINDOWS:
        player = board[cells[0][0]][cells[0][1]]
        if player != EMPTY and all(board[c][r] == player for c, r in cells):
            return player
    return None


def legal_actions(state):
    board, _turn = state
    if _winner(board) is not None:
        return []
    return [col for col in range(COLS) if board[col][-1] == EMPTY]


def result(state, action):
    board, turn = state
    if (
        not isinstance(action, int)
        or not 0 <= action < COLS
        or board[action][-1] != EMPTY
        or _winner(board) is not None
    ):
        raise ValueError(f"Illegal action: {action}")
    column = list(board[action])
    for row in range(ROWS):
        if column[row] == EMPTY:
            column[row] = turn
            break
    new_board = list(board)
    new_board[action] = tuple(column)
    return (tuple(new_board), 3 - turn)


def is_terminal(state):
    board, _turn = state
    if _winner(board) is not None:
        return True
    return all(board[col][-1] != EMPTY for col in range(COLS))


def utility(state, player):
    """Terminal value from player's perspective: +1 win, -1 loss, 0 draw."""
    board, _turn = state
    winner = _winner(board)
    if winner is None:
        return 0
    return 1 if winner == player else -1
