"""
Go's agent - parameter tuning

Plays 100 games (seats alternating, 2 random opening moves) for every combination of:
    model       which trained network (models/<name>.pt)
    lookahead   how many of the network's top moves to check one ply ahead (0 = pure PPO)
    prior       weight of the network's preference in the lookahead score
    value       weight of the network's value head in the lookahead score
against each opponent, and reports the win rate.

Nothing is retrained - these settings only change how the trained network picks its move,
so each setting takes seconds to a few minutes.

    python tests/go_tuning_analysis.py
    python tests/go_tuning_analysis.py --models go_ppo go_ppo_long_greedy go_ppo_long_minimax
    python tests/go_tuning_analysis.py --opponents greedy minimax mcts --games 100

Saves results/go_tuning.csv and results/go_tuning.png
"""

import argparse
import csv
import itertools
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_DIR)

from quoridor.engine import OVER, GameState  # noqa: E402
from quoridor.util import make_agent, play_opening  # noqa: E402

RESULTS_DIR = os.path.join(REPO_DIR, "results")


def make_go_agent(config, seed):
    from quoridor.go_learning_agent import LearningAgent
    model, lookahead, prior, value = config
    return LearningAgent(checkpoint=os.path.join(REPO_DIR, "models", model + ".pt"), seed=seed,
                         lookahead=lookahead, prior_weight=prior, value_weight=value)


##ONE GAME (runs in a worker process)

def play_game(config, opponent, game_idx, seed):
    """Returns (config, opponent, won, plies). Go's agent sits in seat game_idx % 2."""
    seat = game_idx % 2
    agents = [None, None]
    agents[seat] = make_go_agent(config, seed + game_idx)
    agents[1 - seat] = make_agent(opponent, seed=seed + game_idx)
    agents[0].reset(0)
    agents[1].reset(1)

    state = GameState()
    play_opening(state, 2, random.Random(seed * 1000 + game_idx))   # same openings for every setting
    while state.phase != OVER:
        state.step(agents[state.current].act(state.observation(state.current)))
    return config, opponent, state.winner == seat, state.turn


##SETTINGS TO TRY

def all_configs(args):
    configs = []
    for model, k, prior, value in itertools.product(args.models, args.lookahead, args.prior, args.value):
        if k == 0:
            prior, value = 0.0, 0.0        # weights do nothing without lookahead
        config = (model, k, prior, value)
        if config not in configs:
            configs.append(config)
    return configs


def main():
    ap = argparse.ArgumentParser(description="Tune Go's agent")
    ap.add_argument("--models", nargs="+", default=None,
                    help="model names in models/ (default: every go_ppo*.pt found)")
    ap.add_argument("--lookahead", nargs="+", type=int, default=[0, 3, 5, 10, 20])
    ap.add_argument("--prior", nargs="+", type=float, default=[0.0, 1.0])
    ap.add_argument("--value", nargs="+", type=float, default=[0.0, 0.5])
    ap.add_argument("--opponents", nargs="+", default=["greedy", "minimax"],
                    help="add mcts if you have time (much slower)")
    ap.add_argument("--games", type=int, default=100, help="games per setting per opponent")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.models is None:
        found = sorted(f[:-3] for f in os.listdir(os.path.join(REPO_DIR, "models"))
                       if f.startswith("go_ppo") and f.endswith(".pt"))
        args.models = found
    configs = all_configs(args)
    jobs = [(c, o, g) for c in configs for o in args.opponents for g in range(args.games)]
    workers = args.workers or os.cpu_count() or 1
    print(f"{len(configs)} settings x {len(args.opponents)} opponents x {args.games} games = "
          f"{len(jobs)} games on {workers} workers", flush=True)

    # PART 1 - PLAY ALL GAMES
    wins = {}          # (config, opponent) -> [wins, games]
    start = time.time()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(play_game, c, o, g, args.seed) for c, o, g in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            config, opponent, won, _ = f.result()
            w = wins.setdefault((config, opponent), [0, 0])
            w[0] += won
            w[1] += 1
            if i % max(1, len(jobs) // 20) == 0:
                print(f"  {i}/{len(jobs)} games ({time.time() - start:.0f}s)", flush=True)

    # PART 2 - TABLE, best average win rate first
    rows = []
    for config in configs:
        model, k, prior, value = config
        rates = [100 * wins[(config, o)][0] / wins[(config, o)][1] for o in args.opponents]
        rows.append([model, k, prior, value] + [f"{r:.0f}" for r in rates] + [f"{sum(rates) / len(rates):.1f}"])
    rows.sort(key=lambda r: -float(r[-1]))
    headers = ["model", "lookahead", "prior", "value"] + [f"win % vs {o}" for o in args.opponents] + ["average"]

    widths = [max(len(str(x)) for x in [h] + [r[i] for r in rows]) for i, h in enumerate(headers)]
    print()
    print("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print("  ".join(str(x).ljust(w) for x, w in zip(r, widths)))
    best = rows[0]
    print(f"\nbest: model={best[0]} lookahead={best[1]} prior={best[2]} value={best[3]} "
          f"(average win {best[-1]}%)")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "go_tuning.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)
    print("saved results/go_tuning.csv")

    # PART 3 - PLOT: win rate vs lookahead, one line per (model, prior, value)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, len(args.opponents), figsize=(5 * len(args.opponents), 4), squeeze=False)
    for ax, opponent in zip(axes[0], args.opponents):
        lines = {}
        for config in configs:
            model, k, prior, value = config
            w = wins[(config, opponent)]
            keys = [(model, prior, value)] if k else [(model, p, v) for p in args.prior for v in args.value]
            for key in keys:                         # k = 0 is the starting point of every line
                lines.setdefault(key, []).append((k, 100 * w[0] / w[1]))
        for (model, prior, value), pts in sorted(lines.items()):
            pts.sort()
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o",
                    label=f"{model} prior={prior:g} value={value:g}")
        ax.set_title(f"vs {opponent}")
        ax.set_xlabel("lookahead (moves checked)")
        ax.set_ylabel("win %")
        ax.set_ylim(0, 100)
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "go_tuning.png"), dpi=150)
    print("saved results/go_tuning.png")


if __name__ == "__main__":
    main()
