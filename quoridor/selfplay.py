from __future__ import annotations

from typing import Optional, Tuple

from .base_agents import make_agent
from .engine import OVER, GameState, RuleConfig


def play_single_game(
    game_idx: int,
    a_name: str,
    b_name: str,
    seed: Optional[int],
    rules: RuleConfig,
) -> Tuple[Optional[int], int, int]:
    """Run a single self-play game in a worker process."""
    a_seat = game_idx % 2
    agents = [None, None]
    agents[a_seat] = make_agent(a_name, seed=None if seed is None else seed + 2 * game_idx)
    agents[1 - a_seat] = make_agent(b_name, seed=None if seed is None else seed + 2 * game_idx + 1)
    agents[0].reset(0)
    agents[1].reset(1)

    state = GameState(rules)
    while state.phase != OVER:
        state.step(agents[state.current].act(state.observation(state.current)))

    return state.winner, a_seat, state.turn