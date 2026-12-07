"""
MCTS Hyperparameter Sensitivity Analysis

Sweeps 6 MCTS parameters one at a time (holding the others at baseline)
against both GreedyAgent and MinimaxAgent (100 games each = 200 games/point),
using 1 dedicated base seed per parameter sweep (6 seeds total) with varied
per-game openings:
  1. iterations      - 100 to 2000         (seed + 0)
  2. time_limit_ms   - 50 to 500 ms/move   (seed + 1)
  3. exploration     - 0.00 to 1.00        (seed + 2)
  4. rollout_depth   - 2 to 20             (seed + 3)
  5. rollout_epsilon - 0.00 to 1.00        (seed + 4)
  6. wall_weight     - 0.00 to 1.00        (seed + 5)

Presets:
  --preset quick  : ~6-8 min preview (4-5 points/param, use with --games 6)
  --preset 4h     : ~4 hr run at --games 100 --workers 10 (64 points total)
  --preset full   : full fine-grained sweep (103 points total)

Saves:
  - results/mcts_results.csv   (checkpointed after every completed point)
  - results/mcts_results.png   (3 wide x 2 tall grid)

Usage:
    python tests/mcts_analysis.py --quick --games 6 --workers 10
    python tests/mcts_analysis.py --preset 4h --games 100 --workers 10 --max-hours 4
    python tests/mcts_analysis.py --preset full --games 100 --workers 10
"""

import argparse
import csv
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_common import (  # noqa: E402
    GAMES_DIR,
    RESULTS_DIR,
    ci95,
    get_pyplot,
    print_table,
    save_csv,
    save_plot,
)
from quoridor.base_agents import GreedyAgent, MinimaxAgent  # noqa: E402
from quoridor.cem_mcts_agent import MCTSAgent  # noqa: E402
from quoridor.engine import OVER, GameState, RuleConfig  # noqa: E402
from quoridor.util import play_opening  # noqa: E402

# Baseline MCTS configuration held constant while sweeping each single parameter
BASELINE_MCTS = {
    "iterations": 1500,
    "time_limit": None,
    "exploration": 0.65,
    "rollout_depth": 0,
    "rollout_epsilon": 0.15,
    "wall_weight": 0.15,
}

OPPONENTS = ("greedy", "minimax")

CSV_HEADERS = [
    "parameter", "seed", "value", "opponent", "games", "wins", "draws",
    "losses", "win_pct", "ci95_low", "ci95_high", "avg_plies", "avg_move_ms", "avg_game_s",
]


def build_sweeps(time_step_ms: int = 50, preset: str = "full"):
    """Define the 6 parameter sweeps (order determines the 3x2 subplot layout and seed offset)."""
    if preset == "quick":
        return [
            {
                "param": "iterations", "kwarg": "iterations", "scale": 1.0,
                "title": "1. Iterations (quick)", "xlabel": "Iterations per move",
                "values": [200, 600, 1000, 1500, 2000],
                "extra": {"time_limit": None},
            },
            {
                "param": "time_limit_ms", "kwarg": "time_limit", "scale": 0.001,
                "title": "2. Time Limit (quick)", "xlabel": "Time limit per move (ms)",
                "values": [50, 150, 300, 500],
                "extra": {"iterations": 1_000_000},
            },
            {
                "param": "exploration", "kwarg": "exploration", "scale": 1.0,
                "title": "3. Exploration c (quick)", "xlabel": "Exploration constant (c)",
                "values": [0.0, 0.25, 0.5, 0.75, 1.0],
                "extra": {},
            },
            {
                "param": "rollout_depth", "kwarg": "rollout_depth", "scale": 1.0,
                "title": "4. Rollout Depth (quick)", "xlabel": "Rollout depth (plies)",
                "values": [2, 6, 12, 20],
                "extra": {"iterations": 300},
            },
            {
                "param": "rollout_epsilon", "kwarg": "rollout_epsilon", "scale": 1.0,
                "title": "5. Rollout Epsilon (quick)", "xlabel": "Rollout epsilon",
                "values": [0.0, 0.25, 0.5, 0.75, 1.0],
                "extra": {"rollout_depth": 4, "iterations": 300},
            },
            {
                "param": "wall_weight", "kwarg": "wall_weight", "scale": 1.0,
                "title": "6. Wall Weight (quick)", "xlabel": "Wall weight",
                "values": [0.0, 0.25, 0.5, 0.75, 1.0],
                "extra": {},
            },
        ]

    if preset == "4h":
        return [
            {
                "param": "iterations", "kwarg": "iterations", "scale": 1.0,
                "title": "1. Iterations (100–2000)", "xlabel": "Iterations per move",
                "values": [100] + [200 * k for k in range(1, 11)],  # 100, 200 .. 2000 (11 pts)
                "extra": {"time_limit": None},
            },
            {
                "param": "time_limit_ms", "kwarg": "time_limit", "scale": 0.001,
                "title": f"2. Time Limit ({time_step_ms}–{time_step_ms * 10} ms)",
                "xlabel": "Time limit per move (ms)",
                "values": [time_step_ms * k for k in range(1, 11)],  # 50 .. 500 ms (10 pts)
                "extra": {"iterations": 1_000_000},
            },
            {
                "param": "exploration", "kwarg": "exploration", "scale": 1.0,
                "title": "3. Exploration Constant c (0.0–1.0, step 0.10)",
                "xlabel": "Exploration constant (c)",
                "values": [round(0.10 * k, 2) for k in range(11)],  # 0.00 .. 1.00 (11 pts)
                "extra": {},
            },
            {
                "param": "rollout_depth", "kwarg": "rollout_depth", "scale": 1.0,
                "title": "4. Rollout Depth (2–20, step 2 @ 300 iters)",
                "xlabel": "Rollout depth (plies)",
                "values": [2 * k for k in range(1, 11)],  # 2 .. 20 (10 pts)
                "extra": {"iterations": 300},
            },
            {
                "param": "rollout_epsilon", "kwarg": "rollout_epsilon", "scale": 1.0,
                "title": "5. Rollout Epsilon (0.0–1.0 @ d=4, 300 iters)",
                "xlabel": "Rollout epsilon",
                "values": [round(0.10 * k, 2) for k in range(11)],  # 0.00 .. 1.00 (11 pts)
                "extra": {"rollout_depth": 4, "iterations": 300},
            },
            {
                "param": "wall_weight", "kwarg": "wall_weight", "scale": 1.0,
                "title": "6. Wall Weight (0.0–1.0, step 0.10)",
                "xlabel": "Wall weight",
                "values": [round(0.10 * k, 2) for k in range(11)],  # 0.00 .. 1.00 (11 pts)
                "extra": {},
            },
        ]

    # Full fine-grained sweep (103 points)
    return [
        {
            "param": "iterations", "kwarg": "iterations", "scale": 1.0,
            "title": "1. Iterations (100–2000, step 100)", "xlabel": "Iterations per move",
            "values": [100 * k for k in range(1, 21)],  # 100 .. 2000
            "extra": {"time_limit": None},
        },
        {
            "param": "time_limit_ms", "kwarg": "time_limit", "scale": 0.001,
            "title": f"2. Time Limit ({time_step_ms}–{time_step_ms * 10} ms, step {time_step_ms} ms)",
            "xlabel": "Time limit per move (ms)",
            "values": [time_step_ms * k for k in range(1, 11)],  # 50 .. 500 ms
            "extra": {"iterations": 1_000_000},
        },
        {
            "param": "exploration", "kwarg": "exploration", "scale": 1.0,
            "title": "3. Exploration Constant c (0.00–1.00, step 0.05)",
            "xlabel": "Exploration constant (c)",
            "values": [round(0.05 * k, 2) for k in range(21)],  # 0.00 .. 1.00
            "extra": {},
        },
        {
            "param": "rollout_depth", "kwarg": "rollout_depth", "scale": 1.0,
            "title": "4. Rollout Depth (2–20, step 2)", "xlabel": "Rollout depth (plies)",
            "values": [2 * k for k in range(1, 11)],  # 2 .. 20
            "extra": {},
        },
        {
            "param": "rollout_epsilon", "kwarg": "rollout_epsilon", "scale": 1.0,
            "title": "5. Rollout Epsilon (0.00–1.00, step 0.05)", "xlabel": "Rollout epsilon",
            "values": [round(0.05 * k, 2) for k in range(21)],  # 0.00 .. 1.00
            "extra": {"rollout_depth": 6},
        },
        {
            "param": "wall_weight", "kwarg": "wall_weight", "scale": 1.0,
            "title": "6. Wall Weight (0.00–1.00, step 0.05)", "xlabel": "Wall weight",
            "values": [round(0.05 * k, 2) for k in range(21)],  # 0.00 .. 1.00
            "extra": {},
        },
    ]


def _make_opponent(name: str, rules: RuleConfig):
    if name == "greedy":
        return GreedyAgent(rules=rules)
    if name == "minimax":
        return MinimaxAgent(depth=2, rules=rules)
    raise ValueError(f"Unsupported opponent: {name}")


def _play_mcts_match(
    mcts_kwargs: dict,
    opp_name: str,
    game_idx: int,
    sweep_seed: int,
    opening_plies: int,
    fog: bool,
) -> dict:
    """Play one alternating-seat match with varied per-game openings and fixed MCTS seed."""
    rules = RuleConfig(fog_of_war=fog)
    state = GameState(rules)
    play_opening(state, opening_plies, random.Random(sweep_seed * 1000 + game_idx))

    mcts_seat = game_idx % 2
    mcts_agent = MCTSAgent(seed=sweep_seed, rules=rules, **mcts_kwargs)
    opp_agent = _make_opponent(opp_name, rules)

    agents = [None, None]
    agents[mcts_seat] = mcts_agent
    agents[1 - mcts_seat] = opp_agent
    agents[0].reset(0)
    agents[1].reset(1)

    mcts_think = []
    while state.phase != OVER:
        p = state.current
        obs = state.observation(p)
        t0 = time.perf_counter()
        action = agents[p].act(obs)
        dt = time.perf_counter() - t0
        if p == mcts_seat:
            mcts_think.append(dt)
        state.step(action)

    if state.winner is None:
        outcome = "draw"
    elif state.winner == mcts_seat:
        outcome = "win"
    else:
        outcome = "loss"

    return {
        "outcome": outcome,
        "plies": state.turn,
        "mean_ms": 1000.0 * (sum(mcts_think) / max(len(mcts_think), 1)),
        "total_game_s": sum(mcts_think),
    }


def evaluate_point(
    param: str,
    value,
    mcts_kwargs: dict,
    opp_name: str,
    games: int,
    pool,
    sweep_seed: int,
    opening_plies: int,
    fog: bool,
) -> dict:
    """Run `games` matches for a single (parameter value, opponent) pair."""
    results = []
    if pool is None:
        for i in range(games):
            results.append(
                _play_mcts_match(mcts_kwargs, opp_name, i, sweep_seed, opening_plies, fog)
            )
    else:
        futures = [
            pool.submit(
                _play_mcts_match, mcts_kwargs, opp_name, i, sweep_seed, opening_plies, fog
            )
            for i in range(games)
        ]
        for fut in as_completed(futures):
            results.append(fut.result())

    wins = sum(1 for r in results if r["outcome"] == "win")
    draws = sum(1 for r in results if r["outcome"] == "draw")
    losses = sum(1 for r in results if r["outcome"] == "loss")
    win_rate = 100.0 * wins / max(games, 1)
    lo, hi = ci95(wins, games)
    avg_plies = sum(r["plies"] for r in results) / max(games, 1)
    avg_ms = sum(r["mean_ms"] for r in results) / max(games, 1)
    avg_game_s = sum(r["total_game_s"] for r in results) / max(games, 1)

    return {
        "parameter": param,
        "seed": sweep_seed,
        "value": value,
        "opponent": opp_name,
        "games": games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_pct": round(win_rate, 2),
        "ci95_low": round(100.0 * lo, 2),
        "ci95_high": round(100.0 * hi, 2),
        "avg_plies": round(avg_plies, 1),
        "avg_move_ms": round(avg_ms, 2),
        "avg_game_s": round(avg_game_s, 2),
    }


def _checkpoint_csv(records: list, filename: str = "mcts_results.csv") -> None:
    """Silently overwrite the CSV after each completed point so progress is never lost."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, filename)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADERS)
        writer.writerows([[r[h] for h in CSV_HEADERS] for r in records])


def parse_args():
    ap = argparse.ArgumentParser(description="MCTS hyperparameter sweep vs Greedy and Minimax")
    ap.add_argument("--preset", choices=["full", "4h", "quick"], default="full",
                    help="sweep density preset: 'quick' (~6-8m), '4h' (~4h @ 100 games/10 workers), or 'full'")
    ap.add_argument("--quick", action="store_true",
                    help="shortcut for --preset quick")
    ap.add_argument("--games", type=int, default=100,
                    help="games per opponent per parameter value (default: 100 -> 200 total)")
    ap.add_argument("--workers", type=int, default=10,
                    help="max parallel worker processes (default: 10)")
    ap.add_argument("--seed", type=int, default=0,
                    help="base seed; sweep i uses seed + i (6 seeds total for 6 sweeps)")
    ap.add_argument("--opening-plies", type=int, default=2)
    ap.add_argument("--fog", action="store_true")
    ap.add_argument("--time-step-ms", type=int, default=50,
                    help="interval in ms/move for time_limit sweep (default: 50 -> 50..500 ms)")
    ap.add_argument("--max-hours", type=float, default=None,
                    help="optional wall-clock safety limit in hours; stops cleanly and plots completed points")
    ap.add_argument("--params", nargs="*",
                    choices=["iterations", "time_limit_ms", "exploration",
                             "rollout_depth", "rollout_epsilon", "wall_weight"],
                    help="optional subset of parameters to run")
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(GAMES_DIR, exist_ok=True)
    preset = "quick" if args.quick else args.preset
    all_sweeps = build_sweeps(time_step_ms=args.time_step_ms, preset=preset)

    # Assign 1 dedicated base seed per parameter sweep (6 seeds total)
    indexed_sweeps = [
        (args.seed + idx, sweep)
        for idx, sweep in enumerate(all_sweeps)
        if not args.params or sweep["param"] in args.params
    ]

    all_records = []
    t_start = time.perf_counter()
    deadline_s = (args.max_hours * 3600.0) if args.max_hours is not None else None
    max_workers = min(args.games, args.workers or os.cpu_count() or 1)
    stopped_early = False

    print(
        f"Starting MCTS sweep [preset={preset}, games={args.games}/opp, "
        f"workers={max_workers}, max_hours={args.max_hours}]"
    )

    pool = ProcessPoolExecutor(max_workers=max_workers) if max_workers > 1 else None
    try:
        for sweep_seed, sweep in indexed_sweeps:
            if stopped_early:
                break
            param = sweep["param"]
            kwarg = sweep["kwarg"]
            scale = sweep["scale"]
            print(f"\n=== Sweeping {param} (seed={sweep_seed}): {sweep['values']} ===")
            for val in sweep["values"]:
                if deadline_s is not None and (time.perf_counter() - t_start) >= deadline_s:
                    print(f"\nReached --max-hours {args.max_hours}; stopping cleanly and plotting progress.")
                    stopped_early = True
                    break

                raw_val = val * scale
                kwarg_val = (
                    int(round(raw_val))
                    if kwarg in ("iterations", "rollout_depth")
                    else round(raw_val, 6)
                )
                mcts_kwargs = {**BASELINE_MCTS, **sweep["extra"], kwarg: kwarg_val}

                for opp in OPPONENTS:
                    t0 = time.perf_counter()
                    rec = evaluate_point(
                        param=param,
                        value=val,
                        mcts_kwargs=mcts_kwargs,
                        opp_name=opp,
                        games=args.games,
                        pool=pool,
                        sweep_seed=sweep_seed,
                        opening_plies=args.opening_plies,
                        fog=args.fog,
                    )
                    all_records.append(rec)
                    _checkpoint_csv(all_records)
                    elapsed = time.perf_counter() - t0
                    total_min = (time.perf_counter() - t_start) / 60.0
                    print(
                        f"  {param}={val:<6} (seed={sweep_seed}) vs {opp:<7} -> "
                        f"win {rec['win_pct']:5.1f}% ({rec['wins']}-{rec['losses']}-{rec['draws']}) "
                        f"| {rec['avg_move_ms']:6.1f} ms/move ({rec['avg_game_s']:4.1f}s/game) "
                        f"| {elapsed:.1f}s (total {total_min:.1f}m)",
                        flush=True,
                    )
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    rows = [[r[h] for h in CSV_HEADERS] for r in all_records]
    print_table("MCTS Parameter Sensitivity Results", CSV_HEADERS, rows)
    save_csv("mcts_results.csv", CSV_HEADERS, rows)

    plt = get_pyplot()
    if plt is None:
        return

    # 3 wide x 2 tall grid of graphs
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5), sharey=True)
    axes_flat = axes.flatten()

    styles = {
        "greedy": {"color": "#2a6fb0", "marker": "o", "label": "vs Greedy"},
        "minimax": {"color": "#d95f02", "marker": "s", "label": "vs Minimax"},
    }

    for idx, sweep in enumerate(all_sweeps):
        ax = axes_flat[idx]
        param = sweep["param"]
        sweep_seed = args.seed + idx
        subset = [r for r in all_records if r["parameter"] == param]

        for opp in OPPONENTS:
            opp_rows = sorted(
                [r for r in subset if r["opponent"] == opp],
                key=lambda r: r["value"],
            )
            if not opp_rows:
                continue
            xs = [r["value"] for r in opp_rows]
            ys = [r["win_pct"] for r in opp_rows]
            ci_lo = [r["ci95_low"] for r in opp_rows]
            ci_hi = [r["ci95_high"] for r in opp_rows]

            st = styles[opp]
            ax.plot(
                xs,
                ys,
                marker=st["marker"],
                markersize=4.5,
                linewidth=2,
                color=st["color"],
                label=st["label"],
            )
            ax.fill_between(xs, ci_lo, ci_hi, color=st["color"], alpha=0.14)

        ax.axhline(50.0, color="#888888", linestyle="--", linewidth=1, alpha=0.7)
        ax.set_title(f"{sweep['title']} [seed={sweep_seed}]", fontsize=10, fontweight="bold")
        ax.set_xlabel(sweep["xlabel"], fontsize=9.5)
        if idx % 3 == 0:
            ax.set_ylabel("MCTS Win Rate (%)", fontsize=10)
        ax.set_ylim(-3, 103)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(frameon=False, loc="best", fontsize=9)

    fig.suptitle(
        f"MCTS Hyperparameter Sensitivity ({args.games} games vs Greedy & {args.games} games vs Minimax per point)",
        fontsize=13,
        fontweight="bold",
    )
    save_plot(fig, "mcts_results.png")
    print(f"\nCompleted sweep in {(time.perf_counter() - t_start) / 60.0:.1f} min")


if __name__ == "__main__":
    main()