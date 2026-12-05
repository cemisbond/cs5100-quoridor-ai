"""
Human-readable notation.

Cells use algebraic style: column letter a..i plus row number 1..9 ("e1").
Walls use the lower-left cell of the 2x2 block around the wall's centre plus
"h" or "v": "e3h" is the horizontal wall between rows 3 and 4 that spans
columns e and f.
"""

from __future__ import annotations

from .engine import (
    H, N, V, WN, Cell, action_cell, action_wall, is_move_action, move_action, wall_action,
)

COLS = "abcdefghijklmnopqrstuvwxyz" #Added all alphabet for potential expansion


def cell_to_str(cell: Cell) -> str:
    x, y = cell
    return f"{COLS[x]}{y + 1}"


def str_to_cell(text: str) -> Cell:
    t = text.strip().lower()
    if len(t) < 2 or t[0] not in COLS or not t[1:].isdigit():
        raise ValueError(f"not a cell: {text!r}")
    x, y = COLS.index(t[0]), int(t[1:]) - 1
    if not (0 <= x < N):
        raise ValueError(f"column out of range: {text!r}")
    if not (0 <= y < N):
        raise ValueError(f"row out of range: {text!r}")
    return (x, y)

def action_to_str(a: int) -> str:
    if is_move_action(a):
        return cell_to_str(action_cell(a))
    o, cx, cy = action_wall(a)
    return f"{cell_to_str((cx, cy))}{'h' if o == H else 'v'}"


def str_to_action(text: str) -> int:
    t = text.strip().lower().replace(" ", "")
    if len(t) >= 3 and t[-1] in "hv":
        cx, cy = str_to_cell(t[:-1])
        if cx >= WN or cy >= WN:
            raise ValueError(f"a wall cannot be anchored on the last row or column: {text!r}")
        return wall_action(H if t[-1] == "h" else V, cx, cy)
    x, y = str_to_cell(t)
    return move_action(x, y)


# ---------------------------------------------------------------------------
# JavaScript interop (ADJUST AFTER READING THE JS SOURCE)
#
# Many JS Quoridor projects encode a cell as a two-digit "XY" string with
# 1-based column and row. These helpers assume that convention and that the
# JS row 1 is this engine's row 0. Change them once you have confirmed the
# original's convention; parity tests should go through these two functions.
# ---------------------------------------------------------------------------

def cell_to_xy_string(cell: Cell) -> str:
    x, y = cell
    return f"{x + 1}{y + 1}"


def xy_string_to_cell(text: str) -> Cell:
    return (int(text[0]) - 1, int(text[1]) - 1)
