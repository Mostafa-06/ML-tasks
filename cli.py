"""Command-line interface: human vs AI, AI vs AI, human vs human."""

import argparse

from ai import choose_move
from game import COLS, ROWS, initial_state, is_terminal, legal_actions, result, utility

SYMBOLS = {0: ".", 1: "X", 2: "O"}


def render(state):
    board, turn = state
    lines = []
    for row in range(ROWS - 1, -1, -1):
        lines.append(" ".join(SYMBOLS[board[col][row]] for col in range(COLS)))
    lines.append(" ".join(str(col + 1) for col in range(COLS)))
    return "\n".join(lines)


def human_move(state):
    legal = legal_actions(state)
    while True:
        raw = input(f"Player {state[1]}, choose a column 1-8: ").strip()
        if raw.isdigit() and int(raw) - 1 in legal:
            return int(raw) - 1
        print("Illegal move. Legal columns:", [c + 1 for c in legal])


def main():
    parser = argparse.ArgumentParser(description="8x8 Connect Four")
    parser.add_argument("--mode", choices=["human-ai", "ai-ai", "human-human"],
                        default="human-ai")
    parser.add_argument("--difficulty", choices=["easy", "medium", "hard"],
                        default="medium",
                        help="AI level (player 2 in human-ai, player 1 in ai-ai)")
    parser.add_argument("--difficulty2", choices=["easy", "medium", "hard"],
                        default=None,
                        help="player 2 AI level in ai-ai (default: same as --difficulty)")
    args = parser.parse_args()

    while True:
        play_one(args)
        again = input("Play again? [y/N]: ").strip().lower()
        if again not in ("y", "yes"):
            print("Goodbye")
            break


def play_one(args):
    state = initial_state()
    while not is_terminal(state):
        print(render(state))
        _board, turn = state
        human_turn = (
            args.mode == "human-human"
            or (args.mode == "human-ai" and turn == 1)
        )
        if human_turn:
            action = human_move(state)
        else:
            level = args.difficulty
            if args.mode == "ai-ai" and turn == 2 and args.difficulty2:
                level = args.difficulty2
            action, stats = choose_move(state, level)
            print(f"AI (player {turn}, {level}) chooses column {action + 1} "
                  f"[depth {stats.depth_reached}, {stats.nodes} nodes, "
                  f"{stats.seconds:.2f}s]")
        state = result(state, action)

    print(render(state))
    if utility(state, 1) == 1:
        print("Player 1 (X) wins")
    elif utility(state, 2) == 1:
        print("Player 2 (O) wins")
    else:
        print("Draw")


if __name__ == "__main__":
    main()
