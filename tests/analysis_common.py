"""
Shared code for the 3 analysis scripts (proposal p.5, "Results Expected"):
    head_to_head_analysis.py    -> 1. win rate
    computational_analysis.py   -> 2. time per move, nodes expanded, branching factor
    wall_usage_analysis.py      -> 3. wall strategy

All 3 scripts use the same games, so each pairing is played once and saved in
results/games/ as a .jsonl file (one game per line). The other scripts load it
from there instead of playing again (use --fresh to replay).

Pairings from the proposal: baseline vs mcts, baseline vs rl, mcts vs rl
    baseline = depth-2 minimax (alpha-beta)
    mcts     = Cem's MCTSAgent
    rl       = Go's LearningAgent (PPO)
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_DIR)
RESULTS_DIR = os.path.join(REPO_DIR, "results")
GAMES_DIR = os.path.join(RESULTS_DIR, "games")

from quoridor.engine import OVER, GameState, RuleConfig, is_wall_action
from quoridor.util import AGENTS, play_opening

# name used in the report -> name in AGENTS
AGENT_NAMES = {
    "minimax": "minimax",
    "mcts": "mcts",
    "learning": "learning",
    "learning_la": "learning_la",   # Go's agent + 1-ply lookahead
    "greedy": "greedy",
    "random": "random",
    "baseline": "minimax",   
    "rl": "learning",        
}

PAIRINGS = [
    ("minimax", "random"),
    ("minimax", "greedy"),
    ("mcts", "random"),
    ("mcts", "greedy"),
    ("mcts", "minimax"),
    ("learning", "random"),
    ("learning", "greedy"),
    ("learning", "minimax"),
    ("learning", "mcts"),
    ("learning_la", "random"),      # Go's agent + 1-ply lookahead
    ("learning_la", "greedy"),
    ("learning_la", "minimax"),
    ("learning_la", "mcts"),
]


def make_agent(name, seed, rules):
    canonical = AGENT_NAMES[name]
    agent_cls = AGENTS[canonical]
    if canonical == "minimax":
        return agent_cls(depth=2, rules=rules)
    if canonical in ("mcts", "learning", "learning_la"):
        return agent_cls(seed=seed, rules=rules)
    if canonical == "random":
        return agent_cls(seed=seed)
    return agent_cls(rules=rules)


##PLAYING GAMES

def play_game(game_idx, a, b, seed, fog, opening_plies):
    """Play one game and log every move. Agent A sits in seat game_idx % 2 (alternating)."""
    rules = RuleConfig(fog_of_war=fog)
    a_seat = game_idx % 2
    agents = [None, None]
    agents[a_seat] = make_agent(a, seed + 2 * game_idx, rules)
    agents[1 - a_seat] = make_agent(b, seed + 2 * game_idx + 1, rules)
    agents[0].reset(0)
    agents[1].reset(1)
    side = {a_seat: "A", 1 - a_seat: "B"}

    state = GameState(rules)
    play_opening(state, opening_plies, random.Random(seed * 1000 + game_idx))

    moves = []
    while state.phase != OVER:
        p = state.current
        obs = state.observation(p)
        start = time.perf_counter()
        action = agents[p].act(obs)
        think = time.perf_counter() - start
        state.step(action)

        moves.append({
            "ply": state.turn,
            "side": side[p],
            "wall": is_wall_action(action),
            "think": think,                                       # seconds
            "legal": sum(obs["action_mask"]),                     # all legal actions
            "considered": getattr(agents[p], "root_size", None),  # actions after pruning
            "nodes": getattr(agents[p], "nodes", None),           # search nodes for this move
        })

    winner = None if state.winner is None else side[state.winner]
    return {"game": game_idx, "a": a, "b": b, "a_seat": a_seat, "winner": winner,
            "plies": state.turn, "walls_start": rules.walls_per_player, "moves": moves}


def get_games(a, b, args):
    """Load the saved games for a pairing, or play them (in parallel) and save them."""
    if args.games <= 0:
        return []

    name = f"{a}_vs_{b}_n{args.games}_s{args.seed}_o{args.opening_plies}{'_fog' if args.fog else ''}.jsonl"
    path = os.path.join(GAMES_DIR, name)

    if os.path.exists(path) and not args.fresh:
        print(f"loading saved games: results/games/{name}")
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    workers = min(args.games, args.workers or os.cpu_count() or 1)
    print(f"playing {a} vs {b}: {args.games} games on {workers} workers ...", flush=True)
    start = time.time()
    games = []
    if workers <= 1:
        for g in range(args.games):
            games.append(play_game(g, a, b, args.seed, args.fog, args.opening_plies))
            if len(games) % 10 == 0:
                print(f"  {len(games)}/{args.games} done", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(play_game, g, a, b, args.seed, args.fog, args.opening_plies)
                       for g in range(args.games)]
            for f in as_completed(futures):
                games.append(f.result())
                if len(games) % 10 == 0:
                    print(f"  {len(games)}/{args.games} done", flush=True)
    games.sort(key=lambda g: g["game"])

    os.makedirs(GAMES_DIR, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for g in games:
            f.write(json.dumps(g) + "\n")
    print(f"  finished in {time.time() - start:.0f}s")
    return games

def load_all(args):
    """{(a, b): [games]} for every pairing."""
    pairings = PAIRINGS
    if args.pairings:
        pairings = [tuple(p.split(":")) for p in args.pairings]
    return {(a, b): get_games(a, b, args) for a, b in pairings}


##SHARED HELPERS

def make_parser(description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--games", type=int, default=100, help="games per pairing (proposal: 100)")
    ap.add_argument("--pairings", nargs="*", metavar="A:B",
                    help="e.g. mcts:minimax learning:greedy (names: minimax, mcts, learning, greedy, random)")
    ap.add_argument("--workers", type=int, default=None, help="parallel processes (default: all CPUs)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--opening-plies", type=int, default=2, help="random pawn moves at the start")
    ap.add_argument("--fog", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="replay the games instead of loading them")
    ap.add_argument("--no-plots", action="store_true")
    return ap


def moves_of(games, side):
    # all logged moves of one side ("A" or "B")
    return [m for g in games for m in g["moves"] if m["side"] == side]


def ci95(wins, n):
    # 95% confidence interval for a win rate (Wilson score interval)
    if n == 0:
        return 0.0, 0.0
    z = 1.96
    p = wins / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def print_table(title, headers, rows):
    print(f"\n{title}")
    widths = [max(len(str(x)) for x in [h] + [r[i] for r in rows]) for i, h in enumerate(headers)]
    print("  ".join(str(h).ljust(w) for h, w in zip(headers, widths)))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print("  ".join(str(x).ljust(w) for x, w in zip(r, widths)))


def save_csv(filename, headers, rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, filename), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)
    print(f"saved results/{filename}")


def get_pyplot():
    # matplotlib is optional, only needed for the figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        print("matplotlib not installed, skipping plots")
        return None


def save_plot(fig, filename):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, filename), dpi=150)
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"saved results/{filename}")
