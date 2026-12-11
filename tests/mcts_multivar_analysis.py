"""
MCTS Multi-Variable (2D Interaction) Hyperparameter Analysis

Tests pairs of MCTS parameters simultaneously against Minimax, Greedy, and
PPO+LA (learning_la) to capture interaction effects missed by 1D sweeps:
  1. iters_x_c    : iterations x exploration
  2. c_x_wall     : exploration x wall_weight
  3. iters_x_wall : iterations x wall_weight
  4. time_x_c     : time_limit_ms x exploration (optional via --pairs)
  5. c_x_slope    : exploration x sigmoid_slope (optional via --pairs)

Every axis is guaranteed to contain the baseline value (the nearest grid value is
snapped to it), so each heatmap includes the "current default" cell to compare against.

Baseline (the parameters NOT on a grid's axes) comes from, in order of precedence:
  explicit CLI flags  >  best config in results/mcts_wall_grid.csv (--from-wall-grid)  >  BASELINE_MCTS

Note on time_x_c: with a per-move time limit, results depend on CPU contention. Run it
with nothing else on the machine and treat the numbers as specific to this hardware.

Saves:
  - results/mcts_multivar_results.csv  (checkpointed after every completed cell)
  - results/mcts_multivar_results.png  (heatmaps: rows = opponents + average, cols = pairs;
                                        solid box = best cell, dashed = 95% CI overlaps best)

Usage:
    python tests/mcts_multivar_analysis.py --quick --games 10 --workers 10 --fresh
    python tests/mcts_multivar_analysis.py --from-wall-grid --games 100 --workers 10 --fresh
    python tests/mcts_multivar_analysis.py --games 100 --workers 16 --wall-curve 0.5 --wall-weight 0.70
"""

import argparse
import csv
import os
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_common import (  # noqa: E402
    GAMES_DIR,
    RESULTS_DIR,
    ci95,
    get_pyplot,
    print_table,
)
from quoridor.base_agents import GreedyAgent, MinimaxAgent  # noqa: E402
from quoridor.cem_mcts_agent import MCTSAgent  # noqa: E402
from quoridor.engine import RuleConfig  # noqa: E402
from quoridor.util import AGENTS, make_agent, play_game  # noqa: E402

CSV_NAME = "mcts_multivar_results.csv"
PNG_NAME = "mcts_multivar_results.png"
WALL_GRID_CSV = "mcts_wall_grid.csv"

CSV_HEADERS = [
    "pair_id",
    "seed",
    "param_x",
    "val_x",
    "param_y",
    "val_y",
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
    "avg_game_s",
    "avg_walls_used",
    "ran_out_pct",
    "early_wall_pct",
    "late_wall_pct",
    "base_wall_curve",
    "base_wall_weight",
    "base_max_walls",
    "base_exploration",
    "base_sigmoid_slope",
    "config_sig",
]

# Matches current defaults in quoridor/cem_mcts_agent.py
BASELINE_MCTS = {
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

# Parameters that --from-wall-grid / CLI flags can override.
TUNABLE = ("wall_curve", "wall_weight", "max_walls", "exploration", "sigmoid_slope")


def _with_baseline(vals: list, base) -> list:
    """Return vals with the nearest entry replaced by base (if base is not already present)."""
    if base is None or any(abs(v - base) < 1e-9 for v in vals):
        return list(vals)
    nearest = min(range(len(vals)), key=lambda i: abs(vals[i] - base))
    out = list(vals)
    out[nearest] = base
    return sorted(out)


def build_grids(quick: bool, base: dict) -> dict:
    """Return 2D interaction grid definitions keyed by pair_id.
    Scales the wall_weight axis when wall_curve < 1.0 (sqrt curve) and snaps every
    axis so it contains the baseline value."""
    wall_curve = base["wall_curve"]
    if wall_curve < 0.75:
        wall_vals_quick = [0.40, 0.70, 1.00]
        wall_vals_full = [0.25, 0.40, 0.70, 1.00]
    else:
        wall_vals_quick = [0.05, 0.15, 0.35]
        wall_vals_full = [0.05, 0.15, 0.25, 0.35]

    if quick:
        iters = [500, 1500, 2000]
        explore = [0.20, 0.50, 0.80]
        walls = wall_vals_quick
        times = [50, 200, 400]
        slopes = [-0.25, -0.35, -0.50]
    else:
        iters = [500, 1000, 1500, 2000]
        explore = [0.10, 0.30, 0.50, 0.70]
        walls = wall_vals_full
        times = [50, 150, 300, 500]
        slopes = [-0.20, -0.35, -0.50, -0.65]

    wall_label = f"Wall weight (curve={wall_curve:g})"
    axes = {
        "iterations": ("iterations", "iterations", 1.0, "Iterations per move", iters),
        "exploration": ("exploration", "exploration", 1.0, "Exploration (c)", explore),
        "wall_weight": ("wall_weight", "wall_weight", 1.0, wall_label, walls),
        "time_limit_ms": ("time_limit_ms", "time_limit", 0.001, "Time limit (ms/move)", times),
        "sigmoid_slope": ("sigmoid_slope", "sigmoid_slope", 1.0, "Sigmoid slope", slopes),
    }
    specs = {
        "iters_x_c": ("Iterations x Exploration", "iterations", "exploration", {"time_limit": None}),
        "c_x_wall": ("Exploration x Wall Weight", "exploration", "wall_weight", {"time_limit": None}),
        "iters_x_wall": ("Iterations x Wall Weight", "iterations", "wall_weight", {"time_limit": None}),
        "time_x_c": ("Time Limit (ms) x Exploration", "time_limit_ms", "exploration", {"iterations": 1_000_000}),
        "c_x_slope": ("Exploration x Sigmoid Slope", "exploration", "sigmoid_slope", {"time_limit": None}),
    }

    grids = {}
    for pid, (title, xa, ya, extra) in specs.items():
        g = {"title": title, "extra": extra}
        for prefix, axis in (("x", xa), ("y", ya)):
            param, kwarg, scale, label, vals = axes[axis]
            # No baseline time limit exists (baseline is iteration-bound), so don't snap it.
            base_val = None if kwarg == "time_limit" else base.get(kwarg)
            g[f"{prefix}_param"] = param
            g[f"{prefix}_kwarg"] = kwarg
            g[f"{prefix}_scale"] = scale
            g[f"{prefix}_label"] = label
            g[f"{prefix}_vals"] = _with_baseline(vals, base_val)
        grids[pid] = g
    return grids


def load_wall_grid_best(opponents: list) -> dict:
    """Pick the best config from results/mcts_wall_grid.csv.
    Uses the latest stage present (t1 > w2 > w1), counting only configs that were run
    against every requested opponent, ranked by average win % across those opponents."""
    path = os.path.join(RESULTS_DIR, WALL_GRID_CSV)
    if not os.path.exists(path):
        raise SystemExit(f"--from-wall-grid: {path} not found")
    with open(path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    opp_set = set(opponents)
    by_cfg = defaultdict(dict)
    for r in rows:
        if r["opponent"] in opp_set:
            by_cfg[(r["stage"], r["config_id"])][r["opponent"]] = r

    for stage in ("t1", "w2", "w1"):
        complete = [
            (sum(float(r["win_pct"]) for r in per_opp.values()) / len(per_opp), cid, per_opp)
            for (stg, cid), per_opp in by_cfg.items()
            if stg == stage and set(per_opp) == opp_set
        ]
        if not complete:
            continue
        avg_win, cid, per_opp = max(complete, key=lambda t: t[0])
        r = next(iter(per_opp.values()))
        return {
            "wall_curve": float(r["wall_curve"]),
            "wall_weight": float(r["wall_weight"]),
            "max_walls": None if r["max_walls"] == "all" else int(r["max_walls"]),
            "exploration": float(r["exploration"]),
            "sigmoid_slope": float(r["sigmoid_slope"]),
            "_source": f"{WALL_GRID_CSV} stage {stage}: {cid} (avg win {avg_win:.1f}%)",
        }
    raise SystemExit(f"--from-wall-grid: no config in {path} covers opponents {sorted(opp_set)}")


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


def _cast_kwarg(kwarg: str, val, scale: float):
    raw = val * scale
    if kwarg in ("iterations", "rollout_depth"):
        return int(round(raw))
    return round(raw, 6)


def _play_match(
    mcts_kwargs: dict,
    opp_name: str,
    game_idx: int,
    grid_seed: int,
    opening_plies: int,
    fog: bool,
) -> dict:
    """Play one alternating-seat match and record outcome, latency, and wall timing."""
    rules = RuleConfig(fog_of_war=fog)
    mcts_seat = game_idx % 2
    agents = [None, None]
    agents[mcts_seat] = MCTSAgent(seed=grid_seed + 2 * game_idx, rules=rules, **mcts_kwargs)
    agents[1 - mcts_seat] = _make_opponent(opp_name, rules, seed=grid_seed + 2 * game_idx + 1)

    state, moves = play_game(agents, rules, opening_plies, random.Random(grid_seed * 1000 + game_idx))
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
        "total_game_s": sum(mcts_think),
        "walls_used": len(mcts_wall_turns),
        "ran_out": 1 if state.walls_left[mcts_seat] == 0 else 0,
        "early_walls": early_walls,
        "late_walls": late_walls,
    }


def summarize_cell(results: list, meta: dict) -> dict:
    """Aggregate per-game results for one (cell, opponent) into a CSV record."""
    games = len(results)
    n = max(games, 1)
    wins = sum(1 for r in results if r["outcome"] == "win")
    draws = sum(1 for r in results if r["outcome"] == "draw")
    losses = sum(1 for r in results if r["outcome"] == "loss")
    lo, hi = ci95(wins, games)
    total_walls = sum(r["walls_used"] for r in results)

    return {
        **meta,
        "games": games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_pct": round(100.0 * wins / n, 2),
        "ci95_low": round(100.0 * lo, 2),
        "ci95_high": round(100.0 * hi, 2),
        "avg_plies": round(sum(r["plies"] for r in results) / n, 1),
        "avg_move_ms": round(sum(r["mean_ms"] for r in results) / n, 2),
        "avg_game_s": round(sum(r["total_game_s"] for r in results) / n, 2),
        "avg_walls_used": round(total_walls / n, 2),
        "ran_out_pct": round(100.0 * sum(r["ran_out"] for r in results) / n, 1),
        "early_wall_pct": round(100.0 * sum(r["early_walls"] for r in results) / max(total_walls, 1), 1),
        "late_wall_pct": round(100.0 * sum(r["late_walls"] for r in results) / max(total_walls, 1), 1),
    }


def _config_sig(base: dict, games: int, seed: int, opening_plies: int, fog: bool) -> str:
    """Everything outside the grid axes that changes a cell's result."""
    mw = "all" if base["max_walls"] is None else base["max_walls"]
    return (
        f"curve={base['wall_curve']:g}|w={base['wall_weight']:g}|k={mw}|"
        f"c={base['exploration']:g}|s={base['sigmoid_slope']:g}|"
        f"games={games}|seed={seed}|open={opening_plies}|fog={int(fog)}"
    )


def _cell_key(pid: str, val_x, val_y, opp: str, sig: str) -> tuple:
    return (pid, round(float(val_x), 6), round(float(val_y), 6), opp, sig)


def _load_checkpoint(csv_path: str) -> list:
    if not os.path.exists(csv_path):
        return []
    records = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for k in ("seed", "games", "wins", "draws", "losses"):
                row[k] = int(row[k])
            for k in (
                "val_x", "val_y", "win_pct", "ci95_low", "ci95_high",
                "avg_plies", "avg_move_ms", "avg_game_s",
                "avg_walls_used", "ran_out_pct", "late_wall_pct",
            ):
                row[k] = float(row[k])
            row.setdefault("config_sig", "")  # rows from before signatures existed
            records.append(row)
    return records


def _checkpoint_csv(records: list) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, CSV_NAME)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADERS, restval="", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def _mark_best(ax, cells: dict, x_vals: list, y_vals: list) -> None:
    """Solid box on the best cell; dashed boxes on cells whose 95% CI reaches the best's CI.
    cells maps (xi, yi) -> (wins, games). CI overlap is a rough noise flag, not a formal test."""
    from matplotlib.patches import Rectangle

    if not cells:
        return
    stats = {}
    for k, (w, n) in cells.items():
        lo, hi = ci95(w, n)
        stats[k] = (w / max(n, 1), lo, hi)
    best = max(stats, key=lambda k: stats[k][0])
    best_lo = stats[best][1]
    for k, (_, _, hi) in stats.items():
        xi, yi = k
        if k == best:
            ax.add_patch(Rectangle((xi - 0.5, yi - 0.5), 1, 1, fill=False, ec="black", lw=3.0))
        elif hi >= best_lo:
            ax.add_patch(Rectangle((xi - 0.46, yi - 0.46), 0.92, 0.92, fill=False,
                                   ec="black", lw=1.2, ls="--"))


def plot_heatmaps(records: list, grids: dict, pair_ids: list, opponents: list, games: int) -> None:
    plt = get_pyplot()
    if plt is None or not records:
        return

    row_names = list(opponents) + (["average"] if len(opponents) > 1 else [])
    n_rows = len(row_names)
    n_cols = len(pair_ids)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(5.0 * n_cols + 1.0, 4.0 * n_rows + 0.6),
        squeeze=False, layout="constrained",
    )

    last_im = None
    for r_idx, row_name in enumerate(row_names):
        row_opps = set(opponents) if row_name == "average" else {row_name}
        for c_idx, pid in enumerate(pair_ids):
            ax = axes[r_idx][c_idx]
            g = grids[pid]
            x_vals = g["x_vals"]
            y_vals = g["y_vals"]
            x_idx = {round(float(v), 6): i for i, v in enumerate(x_vals)}
            y_idx = {round(float(v), 6): i for i, v in enumerate(y_vals)}

            # (xi, yi) -> [wins, games, opponents seen]; pooled across opponents for "average"
            pooled = defaultdict(lambda: [0, 0, 0])
            for rec in records:
                if rec["pair_id"] != pid or rec["opponent"] not in row_opps:
                    continue
                xi = x_idx.get(round(float(rec["val_x"]), 6))
                yi = y_idx.get(round(float(rec["val_y"]), 6))
                if xi is None or yi is None:
                    continue
                acc = pooled[(xi, yi)]
                acc[0] += int(rec["wins"])
                acc[1] += int(rec["games"])
                acc[2] += 1
            # Only show the average once every opponent has been played for that cell
            cells = {k: (w, n) for k, (w, n, seen) in pooled.items() if seen == len(row_opps)}

            matrix = [[float("nan")] * len(x_vals) for _ in y_vals]
            for (xi, yi), (w, n) in cells.items():
                matrix[yi][xi] = 100.0 * w / max(n, 1)

            last_im = ax.imshow(
                matrix, cmap="RdYlGn", vmin=0.0, vmax=100.0, origin="lower", aspect="auto"
            )

            for yi in range(len(y_vals)):
                for xi in range(len(x_vals)):
                    val = matrix[yi][xi]
                    if val == val:  # not NaN
                        txt_color = "black" if 25.0 <= val <= 80.0 else "white"
                        ax.text(
                            xi, yi, f"{val:.0f}%",
                            ha="center", va="center",
                            color=txt_color, fontsize=9.5, fontweight="bold",
                        )
            _mark_best(ax, cells, x_vals, y_vals)

            ax.set_xticks(range(len(x_vals)))
            ax.set_xticklabels([f"{v:g}" for v in x_vals], fontsize=9)
            ax.set_yticks(range(len(y_vals)))
            ax.set_yticklabels([f"{v:g}" for v in y_vals], fontsize=9)
            ax.set_xlabel(g["x_label"], fontsize=9.5)
            label = "avg (all opps)" if row_name == "average" else f"vs {row_name}"
            if c_idx == 0:
                ax.set_ylabel(f"{label}\n{g['y_label']}", fontsize=9.5, fontweight="bold")
            else:
                ax.set_ylabel(g["y_label"], fontsize=9)
            if r_idx == 0:
                ax.set_title(g["title"], fontsize=11, fontweight="bold")

    if last_im is not None:
        cbar = fig.colorbar(last_im, ax=axes, shrink=0.8, aspect=40)
        cbar.set_label("MCTS Win Rate (%)", fontsize=10)

    fig.suptitle(
        f"MCTS Multi-Variable Interaction Heatmaps ({games} games/cell per opponent)\n"
        "solid box = best cell; dashed = 95% CI overlaps the best (within noise)",
        fontsize=13,
        fontweight="bold",
    )
    # Not save_plot(): its tight_layout() fights constrained layout and clips the colorbar.
    os.makedirs(RESULTS_DIR, exist_ok=True)
    fig.savefig(os.path.join(RESULTS_DIR, PNG_NAME), dpi=150)
    plt.close(fig)
    print(f"saved results/{PNG_NAME}")


def print_top_combos(records: list, pair_ids: list, opponents: list) -> None:
    opp_set = set(opponents)
    print("\n=== Top Multi-Variable Combinations (Averaged Across Active Opponents) ===")
    for pid in pair_ids:
        by_cell = defaultdict(list)
        for r in records:
            if r["pair_id"] == pid and r["opponent"] in opp_set:
                by_cell[(r["param_x"], r["val_x"], r["param_y"], r["val_y"])].append(r)
        ranked = []
        for cell_key, items in by_cell.items():
            avg_win = sum(i["win_pct"] for i in items) / len(items)
            avg_ms = sum(i["avg_move_ms"] for i in items) / len(items)
            avg_late = sum(i["late_wall_pct"] for i in items) / len(items)
            detail = ", ".join(f"{i['opponent']}={i['win_pct']:.1f}%" for i in items)
            ranked.append((avg_win, avg_late, avg_ms, cell_key, detail))
        ranked.sort(key=lambda t: (t[0], t[1]), reverse=True)
        print(f"\n  [{pid}]")
        for avg_win, avg_late, avg_ms, (px, vx, py, vy), detail in ranked[:3]:
            print(
                f"    {px}={vx:g}, {py}={vy:g} -> avg {avg_win:5.1f}% "
                f"({detail}) | late walls {avg_late:4.1f}% | {avg_ms:5.1f} ms/move"
            )


def parse_args():
    ap = argparse.ArgumentParser(description="MCTS 2D multi-variable interaction analysis")
    ap.add_argument("--games", type=int, default=100,
                    help="games per opponent per grid cell (default: 100)")
    ap.add_argument("--workers", type=int, default=10,
                    help="max parallel worker processes (default: 10)")
    ap.add_argument("--seed", type=int, default=0,
                    help="base seed; grid i uses seed + 100 + i")
    ap.add_argument("--opening-plies", type=int, default=2)
    ap.add_argument("--fog", action="store_true")
    ap.add_argument("--quick", action="store_true",
                    help="use 3x3 grids instead of 4x4 (cuts runtime ~45%%)")
    ap.add_argument(
        "--opponents",
        nargs="+",
        default=["minimax", "greedy", "learning_la"],
        help="opponents to evaluate against (default: minimax greedy learning_la)",
    )
    ap.add_argument(
        "--pairs",
        nargs="+",
        default=["iters_x_c", "c_x_wall", "iters_x_wall"],
        choices=["iters_x_c", "c_x_wall", "iters_x_wall", "time_x_c", "c_x_slope"],
        help="2D parameter grids to run",
    )
    ap.add_argument("--from-wall-grid", action="store_true",
                    help=f"take the baseline from the best config in results/{WALL_GRID_CSV}")
    # Baseline overrides; default None = use the wall grid (if requested) or BASELINE_MCTS
    ap.add_argument("--wall-curve", type=float, default=None)
    ap.add_argument("--wall-weight", type=float, default=None)
    ap.add_argument("--max-walls", type=int, default=None)
    ap.add_argument("--exploration", type=float, default=None)
    ap.add_argument("--sigmoid-slope", type=float, default=None)
    ap.add_argument("--max-hours", type=float, default=None,
                    help="optional wall-clock safety limit in hours")
    ap.add_argument("--fresh", action="store_true",
                    help="ignore existing CSV checkpoint and start over")
    return ap.parse_args()


def resolve_baseline(args) -> tuple:
    """Return (base_kwargs, description of where each tuned value came from)."""
    base = dict(BASELINE_MCTS)
    source = "BASELINE_MCTS defaults"
    if args.from_wall_grid:
        best = load_wall_grid_best(args.opponents)
        source = best.pop("_source")
        base.update(best)
    overrides = []
    for k in TUNABLE:
        v = getattr(args, k)
        if v is not None:
            base[k] = v
            overrides.append(f"{k}={v:g}")
    if overrides:
        source += f" + CLI overrides ({', '.join(overrides)})"
    return base, source


def main():
    args = parse_args()
    os.makedirs(GAMES_DIR, exist_ok=True)
    csv_path = os.path.join(RESULTS_DIR, CSV_NAME)

    base_kwargs, base_source = resolve_baseline(args)
    grids = build_grids(quick=args.quick, base=base_kwargs)
    sig = _config_sig(base_kwargs, args.games, args.seed, args.opening_plies, args.fog)
    base_cols = {f"base_{k}": ("all" if base_kwargs[k] is None else base_kwargs[k]) for k in TUNABLE}

    # Validate opponents and checkpoint load cleanly before spawning workers
    test_rules = RuleConfig(fog_of_war=args.fog)
    for opp in args.opponents:
        _make_opponent(opp, test_rules, seed=args.seed)

    loaded = [] if args.fresh else _load_checkpoint(csv_path)
    # Rows from a different baseline/games/seed are kept in the CSV but never reused or plotted.
    records = [r for r in loaded if r["config_sig"] == sig]
    other_records = [r for r in loaded if r["config_sig"] != sig]
    done_keys = {_cell_key(r["pair_id"], r["val_x"], r["val_y"], r["opponent"], sig) for r in records}
    if records:
        print(f"Resuming from {csv_path}: {len(records)} matching entries loaded.")
    if other_records:
        print(f"Ignoring {len(other_records)} checkpoint rows from a different configuration "
              f"(kept in the CSV, not reused).")

    t_start = time.perf_counter()
    deadline_s = (args.max_hours * 3600.0) if args.max_hours is not None else None
    max_workers = min(args.games * len(args.opponents), args.workers or os.cpu_count() or 1)
    stopped_early = False

    total_cells = sum(len(grids[p]["x_vals"]) * len(grids[p]["y_vals"]) for p in args.pairs)
    print(
        f"Starting MCTS multi-variable analysis [{len(args.pairs)} grids, {total_cells} cells, "
        f"opponents={args.opponents}, games={args.games}/opp, workers={max_workers}]\n"
        f"Baseline from {base_source}:\n  "
        + ", ".join(f"{k}={base_kwargs[k]}" for k in TUNABLE)
    )
    if "time_x_c" in args.pairs and max_workers > 1:
        print("WARNING: time_x_c uses a per-move time limit; with parallel workers its results "
              "depend on CPU contention. Avoid running other jobs alongside it.")

    def run_games(mcts_kwargs, opp, grid_seed):
        """Per-game results (sequential) or futures (pooled) for one opponent."""
        game_args = [(mcts_kwargs, opp, i, grid_seed, args.opening_plies, args.fog)
                     for i in range(args.games)]
        if pool is None:
            return [_play_match(*a) for a in game_args]
        return [pool.submit(_play_match, *a) for a in game_args]

    pool = ProcessPoolExecutor(max_workers=max_workers) if max_workers > 1 else None
    try:
        for p_idx, pid in enumerate(args.pairs):
            if stopped_early:
                break
            g = grids[pid]
            grid_seed = args.seed + 100 + p_idx
            print(f"\n=== Grid {pid}: {g['title']} (seed={grid_seed}) ===")
            print(f"    {g['x_param']}: {g['x_vals']}\n    {g['y_param']}: {g['y_vals']}")

            for yv in g["y_vals"]:
                if stopped_early:
                    break
                for xv in g["x_vals"]:
                    if deadline_s is not None and (time.perf_counter() - t_start) >= deadline_s:
                        print(f"\nReached --max-hours {args.max_hours}; stopping cleanly.")
                        stopped_early = True
                        break

                    mcts_kwargs = {
                        **base_kwargs,
                        **g["extra"],
                        g["x_kwarg"]: _cast_kwarg(g["x_kwarg"], xv, g["x_scale"]),
                        g["y_kwarg"]: _cast_kwarg(g["y_kwarg"], yv, g["y_scale"]),
                    }

                    pending = []
                    for opp in args.opponents:
                        if _cell_key(pid, xv, yv, opp, sig) in done_keys:
                            print(
                                f"  [skip] {pid} {g['x_param']}={xv:g}, {g['y_param']}={yv:g} "
                                f"vs {opp:<11} (cached)"
                            )
                        else:
                            pending.append(opp)
                    if not pending:
                        continue

                    # Submit every opponent's games for this cell at once so workers
                    # never sit idle waiting on one opponent's stragglers.
                    t0 = time.perf_counter()
                    jobs = {opp: run_games(mcts_kwargs, opp, grid_seed) for opp in pending}

                    for opp in pending:
                        results = [j if pool is None else j.result() for j in jobs[opp]]
                        rec = summarize_cell(results, {
                            "pair_id": pid,
                            "seed": grid_seed,
                            "param_x": g["x_param"],
                            "val_x": xv,
                            "param_y": g["y_param"],
                            "val_y": yv,
                            "opponent": opp,
                            **base_cols,
                            "config_sig": sig,
                        })
                        records.append(rec)
                        done_keys.add(_cell_key(pid, xv, yv, opp, sig))
                        _checkpoint_csv(other_records + records)
                        print(
                            f"  {g['x_param']}={xv:<5g} {g['y_param']}={yv:<5g} vs {opp:<11} -> "
                            f"win {rec['win_pct']:5.1f}% ({rec['wins']}-{rec['losses']}-{rec['draws']}) "
                            f"| walls {rec['avg_walls_used']:4.1f} (late {rec['late_wall_pct']:4.1f}%) "
                            f"| {rec['avg_move_ms']:5.1f} ms",
                            flush=True,
                        )
                    total_min = (time.perf_counter() - t_start) / 60.0
                    print(f"    cell done in {time.perf_counter() - t0:.1f}s (total {total_min:.1f}m)",
                          flush=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)

    shown = CSV_HEADERS[:CSV_HEADERS.index("base_wall_curve")]
    rows = [[r.get(h, "") for h in shown] for r in records]
    print_table("MCTS Multi-Variable Interaction Results", shown, rows)
    _checkpoint_csv(other_records + records)
    print(f"saved results/{CSV_NAME}")
    plot_heatmaps(records, grids, args.pairs, args.opponents, args.games)
    print_top_combos(records, args.pairs, args.opponents)
    print(f"\nCompleted in {(time.perf_counter() - t_start) / 60.0:.1f} min.")


if __name__ == "__main__":
    main()
