"""
Head-to-head match helper shared by the agent comparison tests.

Usage (from any tests/test_*_vs_*.py file):

    from match_utils import play_match
    result = play_match(lambda: MinimaxAgent(depth=2), lambda: GreedyAgent(), games=10)

Agents are passed as factories so each game gets fresh agents. Seats alternate
every game, so neither agent always gets the first-move advantage. Greedy and
Minimax are deterministic, so `opening_plies` random pawn moves (seeded per
game) are played first to make the games differ.
"""

import random
import time
from typing import Callable, Dict, Optional

from quoridor import GameState, RuleConfig, is_move_action


def play_game(
    agent_a,
    agent_b,
    a_seat: int,
    rules: Optional[RuleConfig] = None,
    opening_plies: int = 0,
    seed: int = 0,
) -> Dict:
    """Play one game. Returns winner ('A', 'B' or None), plies, and per-agent think time."""
    s = GameState(rules)
    agents = [None, None]
    agents[a_seat], agents[1 - a_seat] = agent_a, agent_b
    agents[0].reset(0)
    agents[1].reset(1)
    rng = random.Random(seed)
    think = [0.0, 0.0]

    for _ in range(opening_plies):
        if s.is_over:
            break
        moves = [a for a in s.legal_actions() if is_move_action(a)]
        if not moves:
            break
        s.step(rng.choice(moves))

    while not s.is_over:
        p = s.current
        t0 = time.perf_counter()
        a = agents[p].act(s.observation(p))
        think[p] += time.perf_counter() - t0
        s.step(a)  # raises IllegalActionError if an agent misbehaves

    winner = None if s.winner is None else ("A" if s.winner == a_seat else "B")
    return {
        "winner": winner,
        "plies": s.turn,
        "end_reason": s.end_reason,
        "time_a": think[a_seat],
        "time_b": think[1 - a_seat],
    }


def play_match(
    make_a: Callable,
    make_b: Callable,
    games: int = 10,
    rules: Optional[RuleConfig] = None,
    opening_plies: int = 2,
    seed: int = 0,
    verbose: bool = True,
) -> Dict:
    """Play `games` games with alternating seats and return aggregate stats."""
    res = {"A": 0, "B": 0, "draw": 0, "plies": 0, "time_a": 0.0, "time_b": 0.0}
    name_a = name_b = None
    for g in range(games):
        a, b = make_a(), make_b()
        name_a, name_b = a.name, b.name
        r = play_game(
            a,
            b,
            a_seat=g % 2,
            rules=rules,
            opening_plies=opening_plies,
            seed=seed + g,
        )
        res[r["winner"] or "draw"] += 1
        res["plies"] += r["plies"]
        res["time_a"] += r["time_a"]
        res["time_b"] += r["time_b"]
    res["games"] = games
    if verbose:
        print(
            f"\n{name_a} (A) vs {name_b} (B), {games} games: "
            f"A {res['A']} / B {res['B']} / draw {res['draw']}, "
            f"avg {res['plies'] / max(games, 1):.1f} plies, "
            f"think A {res['time_a']:.2f}s, B {res['time_b']:.2f}s"
        )
    return res