"""Agent registry, factory, the shared game loop, and parallelizable self-play utilities."""

import inspect
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

from .base_agents import Agent, GreedyAgent, MinimaxAgent, RandomAgent
from .engine import OVER, PLAY, GameState, RuleConfig, is_move_action, is_wall_action

# ---------------------------------------------------------------------------
# Agent registry & factory - CEM & GO Agent Imports
# ---------------------------------------------------------------------------

from .cem_mcts_agent import MCTSAgent

AGENTS = {
    "random": RandomAgent,
    "greedy": GreedyAgent,
    "minimax": MinimaxAgent,
    "mcts": MCTSAgent,
}

try:  # the learning agent needs torch; the rest of the package does not
    from .go_learning_agent import LearningAgent
    AGENTS["learning"] = LearningAgent

    class LearningLookaheadAgent(LearningAgent):
        """Go's PPO network + checking its top 10 moves one ply ahead.
        Settings picked with tests/go_tuning_analysis.py: lookahead 10, score = path race only."""
        name = "learning_la"

        def __init__(self, lookahead: int = 10, prior_weight: float = 0.0, **kwargs):
            super().__init__(lookahead=lookahead, prior_weight=prior_weight, **kwargs)

    AGENTS["learning_la"] = LearningLookaheadAgent
except ImportError:
    pass


def make_agent(
    name: str,
    seed: Optional[int] = None,
    rules: Optional[RuleConfig] = None,
    **kwargs,
) -> Agent:
    """Instantiate a registered agent by name, forwarding seed/rules when supported."""
    if name not in AGENTS:
        raise ValueError(f"unknown agent {name!r}; choose from {sorted(AGENTS)}")
    cls = AGENTS[name]
    params = inspect.signature(cls.__init__).parameters
    if "seed" in params and "seed" not in kwargs:
        kwargs["seed"] = seed
    if "rules" in params and rules is not None and "rules" not in kwargs:
        kwargs["rules"] = rules
    return cls(**kwargs)


# ---------------------------------------------------------------------------
# Self-play helpers (kept in an importable module for Windows multiprocessing)
# ---------------------------------------------------------------------------

DEFAULT_OPENING_PLIES = 2


def play_opening(state: GameState, plies: int, rng: random.Random) -> None:
    """Play `plies` random pawn moves (never walls) once the game is in PLAY phase."""
    if state.phase != PLAY:
        return
    for _ in range(plies):
        if state.phase == OVER:
            return
        moves = [a for a in state.legal_actions() if is_move_action(a)]
        state.step(rng.choice(moves))


def play_game(
    agents: Sequence[Agent],
    rules: Optional[RuleConfig] = None,
    opening_plies: int = 0,
    opening_rng: Optional[random.Random] = None,
) -> Tuple[GameState, List[Dict]]:
    """Play one full game: agents[0] sits in seat 0, agents[1] in seat 1.

    This is the single game loop shared by self-play, the analysis scripts, the
    tuning scripts and the tests. Returns the final state plus one record per
    agent move (the random opening moves are not logged):
        player      seat that moved (0 or 1)
        ply         state.turn after the move (1-based)
        action      action index
        wall        True if the action placed a wall
        think       seconds spent in agent.act()
        legal       number of legal actions in the observation
        considered  actions the agent searched at the root (agent.root_size, if it has one)
        nodes       search nodes for the move (agent.nodes, if it has one)
    """
    agents[0].reset(0)
    agents[1].reset(1)
    state = GameState(rules)
    if opening_plies:
        play_opening(state, opening_plies, opening_rng or random.Random())

    moves: List[Dict] = []
    while state.phase != OVER:
        p = state.current
        obs = state.observation(p)
        started = time.perf_counter()
        action = agents[p].act(obs)
        think = time.perf_counter() - started
        state.step(action)   # raises IllegalActionError if an agent misbehaves
        moves.append({
            "player": p,
            "ply": state.turn,
            "action": action,
            "wall": is_wall_action(action),
            "think": think,
            "legal": sum(obs["action_mask"]),
            "considered": getattr(agents[p], "root_size", None),
            "nodes": getattr(agents[p], "nodes", None),
        })
    return state, moves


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
    agents[a_seat] = make_agent(
        a_name, seed=None if seed is None else seed + 2 * game_idx, rules=rules
    )
    agents[1 - a_seat] = make_agent(
        b_name, seed=None if seed is None else seed + 2 * game_idx + 1, rules=rules
    )
    rng = random.Random(None if seed is None else seed * 1_000_003 + game_idx)
    state, _ = play_game(agents, rules, opening_plies, rng)
    return state.winner, a_seat, state.turn