"""
ASCII Rending

- Used to render the board in the terminal for testing purposes
- Renders the board for fog of war for the active player's perspective
- NOTE: Not used for self-play, only player testing in terminal

"""

from __future__ import annotations

from typing import Optional

from .engine import N, NUM_CELLS, OVER, SETUP, WN, GameState
from .notation import COLS

PAWN_CHARS = "12"   # player 0 is drawn as "1", player 1 as "2"


def render_ascii(state: GameState, perspective: Optional[int] = None, player1: str = "", player2: str = "",) -> str:
    rows, cols = 2 * N + 1, 4 * N + 1
    g = [[" "] * cols for _ in range(rows)]

    for r in range(0, rows, 2):
        for c in range(0, cols, 4):
            g[r][c] = "+"
    for c in range(cols):
        if c % 4:
            g[0][c] = "-"
            g[rows - 1][c] = "-"
    for r in range(1, rows, 2):
        g[r][0] = "|"
        g[r][cols - 1] = "|"

    mask = state.visible_mask(perspective) if perspective is not None else [True] * NUM_CELLS
    for y in range(N):
        for x in range(N):
            r, c = 2 * y + 1, 4 * x + 2
            if mask[y * N + x]:
                g[r][c] = "."
            else:
                g[r][c - 1] = g[r][c] = g[r][c + 1] = "~"

    for p, pos in enumerate(state.pos):
        if pos is None:
            continue
        if perspective is None or p == perspective or mask[pos[1] * N + pos[0]]:
            r, c = 2 * pos[1] + 1, 4 * pos[0] + 2
            g[r][c - 1], g[r][c], g[r][c + 1] = " ", PAWN_CHARS[p], " "

    for cy in range(WN):
        for cx in range(WN):
            kind = state.wall_slots[cy * WN + cx]
            if kind == 1:
                r = 2 * cy + 2
                for c in range(4 * cx + 1, 4 * cx + 8):
                    g[r][c] = "="
            elif kind == 2:
                c = 4 * (cx + 1)
                for r in range(2 * cy + 1, 2 * cy + 4):
                    g[r][c] = "#"

    width = cols + 3
    border = "=" * width
    fog_status = "ENABLED" if state.rules.fog_of_war else "DISABLED"

    lines = [
        border,
        "Q  U  O  R  I  D  O  R".center(width),
        border,
        f"PLAYER 1: {player1}".rstrip(),
        f"PLAYER 2: {player2}".rstrip(),
        f"FOG OF WAR: {fog_status}",
        "",
        "   " + "".join(f"  {COLS[x]} " for x in range(N)),
    ]

    for r in range(rows):
        label = f"{(r - 1) // 2 + 1:>2} " if r % 2 else "   "
        lines.append(label + "".join(g[r]))

    if state.phase == OVER:
        status = "Game over: " + ("draw" if state.winner is None else f"Player {state.winner + 1} wins")
        status += f" ({state.end_reason})"
    elif state.phase == SETUP:
        status = f"Setup: Player {state.current + 1} chooses a start cell"
    else:
        status = f"Turn {state.turn}: Player {state.current + 1} to move"
    status += f" | walls left P1={state.walls_left[0]} P2={state.walls_left[1]}"
    lines.append(status)
    return "\n".join(lines)