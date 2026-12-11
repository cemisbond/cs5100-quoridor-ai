"""
Shared code for the 3 analysis scripts (proposal p.5, "Results Expected"):
    head_to_head_analysis.py    -> 1. win rate
    computational_analysis.py   -> 2. time per move, nodes expanded, branching factor
    wall_usage_analysis.py      -> 3. wall strategy

All 3 scripts use the same games, so each pairing is played once and saved in
results/games/ as a .jsonl file (one game per line). The other scripts load it
from there instead of playing again (use --fresh to replay). The filename holds a
hash of both agents' settings (and model file), so changing an agent's defaults
or retraining its model makes the scripts play the games again automatically.

Pairings: a full round robin of the 6 agents (15 pairings, 5 opponents each)
    minimax     = depth-2 alpha-beta (the "baseline" of the proposal)
    mcts        = Cem's MCTSAgent
    learning    = Go's LearningAgent (pure PPO, the "rl" of the proposal)
    learning_la = Go's LearningAgent + 1-ply lookahead
    greedy, random
"""

import argparse
import csv
import hashlib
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

from quoridor.engine import RuleConfig  # noqa: E402
from quoridor.util import AGENTS  # noqa: E402
from quoridor.util import play_game as run_game  # noqa: E402

# The MCTS tuning scripts (mcts_*.py) default to seed 0. The final analysis uses a
# different seed so the reported results come from openings the tuning never saw.
EVAL_SEED = 1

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

# Full round robin: every agent plays every other agent exactly once (5 opponents
# each), so the pooled "overall win %" compares agents over the same opponent set.
ROUND_ROBIN = ["mcts", "learning_la", "minimax", "learning", "greedy", "random"]
PAIRINGS = [(a, b) for i, a in enumerate(ROUND_ROBIN) for b in ROUND_ROBIN[i + 1:]]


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
    side = {a_seat: "A", 1 - a_seat: "B"}

    state, log = run_game(agents, rules, opening_plies, random.Random(seed * 1000 + game_idx))
    moves = [{"ply": m["ply"], "side": side[m["player"]], "wall": m["wall"],
              "think": m["think"],             # seconds
              "legal": m["legal"],             # all legal actions
              "considered": m["considered"],   # actions after pruning
              "nodes": m["nodes"]}             # search nodes for this move
             for m in log]

    winner = None if state.winner is None else side[state.winner]
    return {"game": game_idx, "a": a, "b": b, "a_seat": a_seat, "winner": winner,
            "plies": state.turn, "walls_start": rules.walls_per_player, "moves": moves}


# Attributes that change while an agent plays; every other primitive attribute is a setting.
_RUNTIME_ATTRS = {"player", "nodes", "root_size", "last_seen", "last_value"}


def agent_signature(name, rules):
    """Short hash of an agent's settings (and its model file, if it has one).

    Part of the cache filename, so changing a default (e.g. MCTS exploration) or
    retraining a model makes the analysis replay the games instead of silently
    reusing games played by the old agent."""
    agent = make_agent(name, 0, rules)
    settings = {k: v for k, v in sorted(vars(agent).items())
                if k not in _RUNTIME_ATTRS and isinstance(v, (bool, int, float, str, type(None)))}
    settings["class"] = type(agent).__name__
    checkpoint = settings.pop("checkpoint", None)   # the file contents matter, not its path
    if checkpoint:
        with open(checkpoint, "rb") as f:
            settings["model_md5"] = hashlib.md5(f.read()).hexdigest()
    return hashlib.md5(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:8]


def get_games(a, b, args):
    """Load the saved games for a pairing, or play them (in parallel) and save them."""
    if args.games <= 0:
        return []

    rules = RuleConfig(fog_of_war=args.fog)
    sig = agent_signature(a, rules) + agent_signature(b, rules)
    name = (f"{a}_vs_{b}_n{args.games}_s{args.seed}_o{args.opening_plies}"
            f"{'_fog' if args.fog else ''}_{sig}.jsonl")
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
                    help="e.g. mcts:minimax learning_la:minimax (names: minimax, mcts, learning, learning_la, greedy, random)")
    ap.add_argument("--workers", type=int, default=None, help="parallel processes (default: all CPUs)")
    ap.add_argument("--seed", type=int, default=EVAL_SEED,
                    help=f"base seed (default {EVAL_SEED}; the MCTS tuning scripts used 0)")
    # 2 random pawn moves allow only 9 openings, so two deterministic agents could play at most
    # 18 different games (9 openings x 2 seat orders). 4 moves give 100 openings.
    ap.add_argument("--opening-plies", type=int, default=4,
                    help="random pawn moves at the start (default 4 = 100 distinct openings)")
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
