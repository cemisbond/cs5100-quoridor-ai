"""
MCTS Wall Policy & Joint Hyperparameter Grid Search

Runs three chained optimization stages against Minimax, Greedy, and PPO+LA (learning_la):
- W1: Linear vs. Sqrt wall_curve (6 configs)
- W2: Root candidate-wall top-K pruning using the best W1 config (4 configs)
- T1: Joint grid over exploration x sigmoid_slope x top 2 W1 configs (12 configs)

Checkpoints every completed point to results/mcts_wall_grid.csv (resumes automatically)
and saves a 3-panel comparison plot to results/mcts_wall_grid.png.

Usage:
    python tests/mcts_wall_grid.py --games 10 --workers 10        # ~11-13 min smoke test
    python tests/mcts_wall_grid.py --games 100 --workers 10       # ~1.8-2.1 hr full run
    python tests/mcts_wall_grid.py --games 100 --workers 16       # ~1.2-1.4 hr full run
    python tests/mcts_wall_grid.py --games 100 --workers 10 --stages w1 w2
"""

import argparse
import csv
import os
import random
import sys
import time
from collections import defaultdict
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
from quoridor.engine import RuleConfig  # noqa: E402
from quoridor.util import AGENTS, make_agent, play_game  # noqa: E402

CSV_NAME = "mcts_wall_grid.csv"
PNG_NAME = "mcts_wall_grid.png"

HEADERS = [
    "stage",
    "config_id",
    "wall_curve",
    "wall_weight",
    "max_walls",
    "exploration",
    "sigmoid_slope",
    "opponent",
    "games",
    "wins",
    "draws",
    "losses",
    "win_pct",
    "ci95_low",
    "ci95_high",
    "avg_plies",
    "avg_move_ms",
    "avg_walls_used",
    "ran_out_pct",
    "early_wall_pct",
    "late_wall_pct",
]

# Starting point of the wall grid run (the MCTSAgent defaults at the time, before tuning).
# The tuned defaults now in quoridor/cem_mcts_agent.py came out of this grid and mcts_multivar_analysis.py.
BASELINE_KWARGS = {
    "iterations": 1500,
    "time_limit": None,
    "exploration": 0.5,
    "rollout_depth": 0,
    "rollout_epsilon": 0.15,
    "wall_weight": 0.15,
    "wall_curve": 1.0,
    "sigmoid_slope": -0.35,
    "max_walls": None,
}

# Stage W1: Linear vs. Progressive (sqrt) wall valuation
W1_CONFIGS = [
    {"config_id": "lin_w0.15", "wall_curve": 1.0, "wall_weight": 0.15},
    {"config_id": "lin_w0.25", "wall_curve": 1.0, "wall_weight": 0.25},
    {"config_id": "lin_w0.35", "wall_curve": 1.0, "wall_weight": 0.35},
    {"config_id": "sqrt_w0.40", "wall_curve": 0.5, "wall_weight": 0.40},
    {"config_id": "sqrt_w0.70", "wall_curve": 0.5, "wall_weight": 0.70},
    {"config_id": "sqrt_w1.00", "wall_curve": 0.5, "wall_weight": 1.00},
]

# Stage W2: Root wall-gain top-K pruning caps
W2_MAX_WALLS = [None, 10, 8, 6]

# Stage T1: Joint exploration x sigmoid_slope grid
T1_EXPLORATIONS = [0.15, 0.30, 0.50]
T1_SLOPES = [-0.35, -0.50]

OPP_COLORS = {
    "minimax": "#d95f02",
    "baseline": "#d95f02",
    "greedy": "#2a6fb0",
    "learning_la": "#1b9e77",
    "rl": "#1b9e77",
    "learning": "#7570b3",
}
FALLBACK_COLORS = ["#d95f02", "#2a6fb0", "#1b9e77", "#7570b3"]


def _make_opponent(name: str, rules: RuleConfig, seed: int = 0):
    if name == "greedy":
        return GreedyAgent(rules=rules)
    if name in ("minimax", "baseline"):
        return MinimaxAgent(depth=2, rules=rules)
    if name in ("rl", "learning_la"):
        if "learning_la" in AGENTS:
            return AGENTS["learning_la"](rules=rules, seed=seed)
        if "learning" in AGENTS:
            return AGENTS["learning"](rules=rules, seed=seed)
        raise ValueError("Learning agent unavailable (is PyTorch installed?)")
    if name == "learning":
        if "learning" in AGENTS:
            return AGENTS["learning"](rules=rules, seed=seed)
        raise ValueError("Learning agent unavailable (is PyTorch installed?)")
    if name in AGENTS:
        return make_agent(name, seed=seed, rules=rules)
    raise ValueError(f"Unsupported opponent '{name}'. Available: {sorted(AGENTS)}")


def _play_match(
    mcts_kwargs: dict,
    opp_name: str,
    game_idx: int,
    seed: int,
    opening_plies: int,
    fog: bool,
) -> dict:
    """Play one alternating-seat match and record outcome, latency, and wall timing."""
    rules = RuleConfig(fog_of_war=fog)
    mcts_seat = game_idx % 2
    agents = [None, None]
    agents[mcts_seat] = MCTSAgent(seed=seed + 2 * game_idx, rules=rules, **mcts_kwargs)
    agents[1 - mcts_seat] = _make_opponent(opp_name, rules, seed=seed + 2 * game_idx + 1)

    state, moves = play_game(agents, rules, opening_plies, random.Random(seed * 1000 + game_idx))
    mine = [m for m in moves if m["player"] == mcts_seat]
    mcts_think = [m["think"] for m in mine]
    mcts_wall_turns = [m["ply"] - 1 for m in mine if m["wall"]]   # ply index before the move

    if state.winner is None:
        outcome = "draw"
    elif state.winner == mcts_seat:
        outcome = "win"
    else:
        outcome = "loss"

    total_plies = max(state.turn, 1)
    early_walls = sum(1 for t in mcts_wall_turns if t < total_plies / 3.0)
    late_walls = sum(1 for t in mcts_wall_turns if t >= 2.0 * total_plies / 3.0)

    return {
        "outcome": outcome,
        "plies": state.turn,
        "mean_ms": 1000.0 * (sum(mcts_think) / max(len(mcts_think), 1)),
        "walls_used": len(mcts_wall_turns),
        "ran_out": 1 if state.walls_left[mcts_seat] == 0 else 0,
        "early_walls": early_walls,
        "late_walls": late_walls,
    }


def evaluate_config(
    pool,
    stage: str,
    config_id: str,
    mcts_kwargs: dict,
    opp_name: str,
    games: int,
    seed: int,
    opening_plies: int,
    fog: bool,
) -> dict:
    if pool is None:
        results = [
            _play_match(mcts_kwargs, opp_name, i, seed, opening_plies, fog)
            for i in range(games)
        ]
    else:
        futures = [
            pool.submit(_play_match, mcts_kwargs, opp_name, i, seed, opening_plies, fog)
            for i in range(games)
        ]
        results = [f.result() for f in as_completed(futures)]

    wins = sum(1 for r in results if r["outcome"] == "win")
    draws = sum(1 for r in results if r["outcome"] == "draw")
    losses = sum(1 for r in results if r["outcome"] == "loss")
    win_pct = 100.0 * wins / max(games, 1)
    lo, hi = ci95(wins, games)

    total_walls = sum(r["walls_used"] for r in results)
    early_walls = sum(r["early_walls"] for r in results)
    late_walls = sum(r["late_walls"] for r in results)

    return {
        "stage": stage,
        "config_id": config_id,
        "wall_curve": mcts_kwargs["wall_curve"],
        "wall_weight": mcts_kwargs["wall_weight"],
        "max_walls": "all" if mcts_kwargs["max_walls"] is None else mcts_kwargs["max_walls"],
        "exploration": mcts_kwargs["exploration"],
        "sigmoid_slope": mcts_kwargs["sigmoid_slope"],
        "opponent": opp_name,
        "games": games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_pct": round(win_pct, 2),
        "ci95_low": round(100.0 * lo, 2),
        "ci95_high": round(100.0 * hi, 2),
        "avg_plies": round(sum(r["plies"] for r in results) / max(games, 1), 1),
        "avg_move_ms": round(sum(r["mean_ms"] for r in results) / max(games, 1), 1),
        "avg_walls_used": round(total_walls / max(games, 1), 2),
        "ran_out_pct": round(100.0 * sum(r["ran_out"] for r in results) / max(games, 1), 1),
        "early_wall_pct": round(100.0 * early_walls / max(total_walls, 1), 1),
        "late_wall_pct": round(100.0 * late_walls / max(total_walls, 1), 1),
    }


def load_checkpoint(csv_path: str) -> list:
    if not os.path.exists(csv_path):
        return []
    records = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for k in ("games", "wins", "draws", "losses"):
                row[k] = int(row[k])
            for k in (
                "wall_curve", "wall_weight", "exploration", "sigmoid_slope",
                "win_pct", "ci95_low", "ci95_high", "avg_plies", "avg_move_ms",
                "avg_walls_used", "ran_out_pct", "early_wall_pct", "late_wall_pct",
            ):
                row[k] = float(row[k])
            records.append(row)
    return records


def save_checkpoint(records: list) -> None:
    rows = [[r[h] for h in HEADERS] for r in records]
    save_csv(CSV_NAME, HEADERS, rows)


def rank_stage_configs(records: list, stage: str, opponents: list = None) -> list:
    """Rank configs in a stage by average win_pct across the active opponents."""
    opp_set = set(opponents) if opponents is not None else None
    by_cfg = defaultdict(list)
    for r in records:
        if r["stage"] == stage and (opp_set is None or r["opponent"] in opp_set):
            by_cfg[r["config_id"]].append(r)
    ranked = []
    for cfg_id, items in by_cfg.items():
        avg_win = sum(x["win_pct"] for x in items) / len(items)
        avg_late = sum(x["late_wall_pct"] for x in items) / len(items)
        sample = items[0]
        ranked.append((avg_win, avg_late, cfg_id, sample))
    ranked.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return ranked


def plot_results(records: list, opponents: list) -> None:
    plt = get_pyplot()
    if plt is None or not records:
        return

    fig, axes = plt.subplots(1, 3, figsize=(19, 5.8), sharey=True)
    stage_meta = [
        ("w1", "W1: Linear vs. Sqrt Wall Curve"),
        ("w2", "W2: Root Wall-Gain Top-K Cap"),
        ("t1", "T1: Top Joint Grid Configs"),
    ]

    for ax, (stage, title) in zip(axes, stage_meta):
        ranked = rank_stage_configs(records, stage, opponents)
        if not ranked:
            ax.set_title(f"{title} (not run)")
            continue
        ranked = ranked[:8]
        cfg_ids = [t[2] for t in ranked]
        x = list(range(len(cfg_ids)))
        width = 0.8 / max(len(opponents), 1)

        for o_idx, opp in enumerate(opponents):
            ys = []
            for cid in cfg_ids:
                match = [
                    r["win_pct"]
                    for r in records
                    if r["stage"] == stage and r["config_id"] == cid and r["opponent"] == opp
                ]
                ys.append(match[0] if match else 0.0)
            offsets = [xi - 0.4 + width * (o_idx + 0.5) for xi in x]
            color = OPP_COLORS.get(opp, FALLBACK_COLORS[o_idx % len(FALLBACK_COLORS)])
            ax.bar(offsets, ys, width=width, color=color, label=f"vs {opp}", alpha=0.88)

        ax.axhline(50.0, color="#666666", linestyle="--", linewidth=1)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(cfg_ids, rotation=32, ha="right", fontsize=8.5)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.legend(frameon=False, fontsize=8.5)

    axes[0].set_ylabel("MCTS Win Rate (%)", fontsize=10)
    fig.suptitle(
        f"MCTS Wall Policy & Joint Grid Optimization (vs {', '.join(opponents)})",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    save_plot(fig, PNG_NAME)


def parse_args():
    ap = argparse.ArgumentParser(description="MCTS W1/W2/T1 wall policy and joint grid search")
    ap.add_argument("--games", type=int, default=100, help="games per opponent per config (default: 100)")
    ap.add_argument("--workers", type=int, default=10, help="max parallel worker processes (default: 10)")
    ap.add_argument("--seed", type=int, default=0, help="base RNG seed (default: 0)")
    ap.add_argument("--opening-plies", type=int, default=2)
    ap.add_argument("--fog", action="store_true")
    ap.add_argument(
        "--opponents",
        nargs="+",
        default=["minimax", "greedy", "learning_la"],
        help="opponents to test against (default: minimax greedy learning_la)",
    )
    ap.add_argument(
        "--stages",
        nargs="+",
        default=["w1", "w2", "t1"],
        choices=["w1", "w2", "t1"],
        help="stages to run (default: w1 w2 t1)",
    )
    ap.add_argument("--fresh", action="store_true", help="ignore existing CSV checkpoint")
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(GAMES_DIR, exist_ok=True)
    csv_path = os.path.join(RESULTS_DIR, CSV_NAME)

    records = [] if args.fresh else load_checkpoint(csv_path)
    done_keys = {(r["stage"], r["config_id"], r["opponent"]) for r in records}
    if records:
        print(f"Resuming from {csv_path}: {len(records)} completed entries loaded.")

    # Verify opponents and checkpoint load cleanly before spawning worker pool
    test_rules = RuleConfig(fog_of_war=args.fog)
    for opp in args.opponents:
        _make_opponent(opp, test_rules, seed=args.seed)

    t_start = time.perf_counter()
    max_workers = min(args.games, args.workers or os.cpu_count() or 1)
    pool = ProcessPoolExecutor(max_workers=max_workers) if max_workers > 1 else None

    def run_stage(stage: str, configs: list, stage_seed: int):
        print(f"\n=== Stage {stage.upper()} ({len(configs)} configs x {len(args.opponents)} opponents x {args.games} games) ===")
        for cfg in configs:
            cid = cfg["config_id"]
            kwargs = {**BASELINE_KWARGS, **{k: v for k, v in cfg.items() if k != "config_id"}}
            for opp in args.opponents:
                key = (stage, cid, opp)
                if key in done_keys:
                    print(f"  [skip] {stage} {cid:<18} vs {opp:<11} (already in CSV)")
                    continue
                t0 = time.perf_counter()
                rec = evaluate_config(
                    pool=pool,
                    stage=stage,
                    config_id=cid,
                    mcts_kwargs=kwargs,
                    opp_name=opp,
                    games=args.games,
                    seed=stage_seed,
                    opening_plies=args.opening_plies,
                    fog=args.fog,
                )
                records.append(rec)
                done_keys.add(key)
                save_checkpoint(records)
                dt = time.perf_counter() - t0
                print(
                    f"  {cid:<18} vs {opp:<11} -> "
                    f"win {rec['win_pct']:5.1f}% ({rec['wins']}-{rec['losses']}-{rec['draws']}) | "
                    f"walls {rec['avg_walls_used']:4.1f} (out {rec['ran_out_pct']:4.1f}%, late {rec['late_wall_pct']:4.1f}%) | "
                    f"{rec['avg_move_ms']:5.1f} ms | {dt:.1f}s",
                    flush=True,
                )

    try:
        if "w1" in args.stages:
            run_stage("w1", W1_CONFIGS, stage_seed=args.seed + 10)

        w1_ranked = rank_stage_configs(records, "w1", args.opponents)
        best_w1 = (
            {"wall_curve": w1_ranked[0][3]["wall_curve"], "wall_weight": w1_ranked[0][3]["wall_weight"], "tag": w1_ranked[0][2]}
            if w1_ranked
            else {"wall_curve": 0.5, "wall_weight": 0.70, "tag": "sqrt_w0.70"}
        )

        if "w2" in args.stages:
            w2_configs = [
                {
                    "config_id": f"{best_w1['tag']}_k{'all' if k is None else k}",
                    "wall_curve": best_w1["wall_curve"],
                    "wall_weight": best_w1["wall_weight"],
                    "max_walls": k,
                }
                for k in W2_MAX_WALLS
            ]
            run_stage("w2", w2_configs, stage_seed=args.seed + 20)

        w2_ranked = rank_stage_configs(records, "w2", args.opponents)
        best_k_raw = w2_ranked[0][3]["max_walls"] if w2_ranked else "all"
        best_max_walls = None if str(best_k_raw) == "all" else int(best_k_raw)

        if "t1" in args.stages:
            top2_w1 = (
                [
                    {"wall_curve": item[3]["wall_curve"], "wall_weight": item[3]["wall_weight"], "tag": item[2]}
                    for item in w1_ranked[:2]
                ]
                if len(w1_ranked) >= 2
                else [
                    {"wall_curve": 1.0, "wall_weight": 0.25, "tag": "lin_w0.25"},
                    {"wall_curve": 0.5, "wall_weight": 0.70, "tag": "sqrt_w0.70"},
                ]
            )
            t1_configs = []
            for wcfg in top2_w1:
                for c in T1_EXPLORATIONS:
                    for slope in T1_SLOPES:
                        t1_configs.append({
                            "config_id": f"{wcfg['tag']}_c{c:.2f}_s{abs(slope):.2f}",
                            "wall_curve": wcfg["wall_curve"],
                            "wall_weight": wcfg["wall_weight"],
                            "max_walls": best_max_walls,
                            "exploration": c,
                            "sigmoid_slope": slope,
                        })
            run_stage("t1", t1_configs, stage_seed=args.seed + 30)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    rows = [[r[h] for h in HEADERS] for r in records]
    print_table("MCTS Wall Policy & Joint Grid Results", HEADERS, rows)
    save_checkpoint(records)
    plot_results(records, args.opponents)

    final_stage = "t1" if "t1" in args.stages else args.stages[-1]
    top = rank_stage_configs(records, final_stage, args.opponents)[:3]
    if top:
        print(f"\nTop 3 configs from {final_stage.upper()} (candidates for 3-seed confirmation):")
        for avg_win, avg_late, cid, _ in top:
            print(f"  {cid:<24} avg win: {avg_win:5.1f}% | avg late walls: {avg_late:4.1f}%")

    print(f"\nDone in {(time.perf_counter() - t_start) / 60.0:.1f} min.")


if __name__ == "__main__":
    main()