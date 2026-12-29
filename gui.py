"""Bonus Tkinter GUI. Uses only the five game-interface functions."""

import argparse
import tkinter as tk

from ai import choose_move
from game import COLS, ROWS, initial_state, is_terminal, legal_actions, result, utility

CELL = 64
COLOURS = {0: "white", 1: "#d62728", 2: "#f2c500"}


class ConnectFourGUI:
    def __init__(self, root, mode="human-ai", difficulty="medium", difficulty2=None):
        self.root = root
        self.mode = mode
        self.difficulty = difficulty
        self.difficulty2 = difficulty2 or difficulty
        self.state = initial_state()
        root.title("Connect Four 8x8")
        self.status = tk.Label(root, text="", font=("Arial", 14))
        self.status.pack()
        self.canvas = tk.Canvas(root, width=COLS * CELL, height=ROWS * CELL,
                                background="#2456a6")
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.on_click)
        buttons = tk.Frame(root)
        buttons.pack()
        tk.Button(buttons, text="New game", command=self.reset).pack(side="left")
        tk.Button(buttons, text="Quit", command=root.destroy).pack(side="left")
        self.draw()
        self.maybe_ai_move()

    def reset(self):
        self.state = initial_state()
        self.draw()
        self.maybe_ai_move()

    def human_turn(self):
        _board, turn = self.state
        return self.mode == "human-human" or (
            self.mode == "human-ai" and turn == 1)

    def draw(self):
        board, turn = self.state
        self.canvas.delete("all")
        for col in range(COLS):
            for row in range(ROWS):
                x0, y0 = col * CELL + 6, (ROWS - 1 - row) * CELL + 6
                self.canvas.create_oval(
                    x0, y0, x0 + CELL - 12, y0 + CELL - 12,
                    fill=COLOURS[board[col][row]], outline="")
        if is_terminal(self.state):
            if utility(self.state, 1) == 1:
                text = "Player 1 (red) wins"
            elif utility(self.state, 2) == 1:
                text = "Player 2 (yellow) wins"
            else:
                text = "Draw"
        else:
            text = f"Player {turn} to move"
        self.status.config(text=text)

    def on_click(self, event):
        if is_terminal(self.state) or not self.human_turn():
            return
        column = event.x // CELL
        if column in legal_actions(self.state):
            self.state = result(self.state, column)
            self.draw()
            self.root.after(150, self.maybe_ai_move)

    def maybe_ai_move(self):
        if is_terminal(self.state) or self.human_turn():
            return
        _board, turn = self.state
        level = self.difficulty2 if (self.mode == "ai-ai" and turn == 2) else self.difficulty
        action, _stats = choose_move(self.state, level)
        self.state = result(self.state, action)
        self.draw()
        if self.mode == "ai-ai" and not is_terminal(self.state):
            self.root.after(400, self.maybe_ai_move)


def main():
    parser = argparse.ArgumentParser(description="Connect Four 8x8 GUI (bonus)")
    parser.add_argument("--mode", choices=["human-ai", "ai-ai", "human-human"],
                        default="human-ai")
    parser.add_argument("--difficulty", choices=["easy", "medium", "hard"],
                        default="medium")
    parser.add_argument("--difficulty2", choices=["easy", "medium", "hard"],
                        default=None,
                        help="player 2 AI level in ai-ai")
    args = parser.parse_args()
    root = tk.Tk()
    ConnectFourGUI(root, args.mode, args.difficulty, args.difficulty2)
    root.mainloop()


if __name__ == "__main__":
    main()
