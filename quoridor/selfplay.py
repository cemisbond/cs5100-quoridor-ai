from __future__ import annotations

import random
from typing import Optional, Tuple

from .base_agents import make_agent
from .engine import OVER, GameState, RuleConfig, is_move_action

# Random pawn moves played before the agents take over. Greedy, minimax and the
# learning agent (arg-max) are deterministic, so without this every game with the
# same seat order is an exact replay and N games are really 2 distinct games.
DEFAULT_OPENING_PLIES = 2


def play_opening(state: GameState, plies: int, rng: random.Random) -> None:
    """Play `plies` random pawn moves (never walls) so games start from different positions."""
    for _ in range(plies):
        if state.phase == OVER:
            return
        moves = [a for a in state.legal_actions() if is_move_action(a)]
        state.step(rng.choice(moves))


def play_single_game(
    game_idx: int,
    a_name: str,
    b_name: str,
    seed: Optional[int],
    rules: RuleConfig,
    opening_plies: int = DEFAULT_OPENING_PLIES,
) -> Tuple[Optional[int], int, int]:
    """Run a single self-play game in a worker process. Returns (winner seat, A's seat, plies)."""
    a_seat = game_idx % 2  # alternate seats for fairness
    agents = [None, None]
    agents[a_seat] = make_agent(a_name, seed=None if seed is None else seed + 2 * game_idx)
    agents[1 - a_seat] = make_agent(b_name, seed=None if seed is None else seed + 2 * game_idx + 1)
    agents[0].reset(0)
    agents[1].reset(1)

    state = GameState(rules)
    # Seeded per game so a run with --seed is reproducible; unseeded runs differ every time
    rng = random.Random(None if seed is None else seed * 1_000_003 + game_idx)
    play_opening(state, opening_plies, rng)
    while state.phase != OVER:
        state.step(agents[state.current].act(state.observation(state.current)))

    return state.winner, a_seat, state.turn
