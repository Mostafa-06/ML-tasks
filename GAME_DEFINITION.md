# Game definition — Connect Four 8×8

- **Board:** 8 columns × 8 rows (larger than the standard 6×7).
- **Players:** two players alternate turns. On a turn, a player chooses a
  column and their piece falls to the lowest empty cell in that column.
- **First move:** player 1 moves first (`initial_state()` returns `turn = 1`).
- **Win:** the first player to form four consecutive pieces horizontally,
  vertically, or diagonally wins. A four-in-a-row inside a longer line
  (for example five in a row) also counts.
- **Draw:** if the board fills completely with no four in a row, the game
  is a draw.
- **State:** `(board, turn)`, where `board` is eight columns of eight
  cells from bottom to top (`0` empty, `1` player one, `2` player two)
  and `turn` is the player to move. States are immutable: applying a move
  returns a new state.
- **Action:** a column number from 0 to 7 (shown to humans as 1 to 8).
- **Interface:** `initial_state()`, `legal_actions(state)`,
  `result(state, action)`, `is_terminal(state)`, and
  `utility(state, player)` (+1 win, −1 loss, 0 draw, terminal states
  only). The CLI, the GUI and the search use these five functions; the evaluation
  function in `ai.py` is the only place that reads the board layout directly,
  because a Connect Four evaluation is inherently game-specific.
