"""
3. Wall Strategy Comparison (proposal p.5)

For each agent:
- average walls used per game (out of 10)
- when the first wall is placed (% of the way through the game)
- wall depletion: % of its walls placed in the early / mid / late third of the game
- % of games where it ran out of walls
- win rate per wall used (wins / walls used)
- win rate grouped by how many walls were used (0-2, 3-5, 6-8, 9-10)

    python tests/wall_usage_analysis.py --games 100

Saves results/wall_usage.csv, results/wall_winrate_by_walls.csv, results/wall_depletion.png
"""

import os
import sys
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_common import get_pyplot, load_all, make_parser, print_table, save_csv, save_plot  # noqa: E402

GROUPS = [(0, 2), (3, 5), (6, 8), (9, 10)]


def wall_info(game, side):
    """Walls of one agent in one game. Progress = ply / total plies (0 to 1)."""
    walls = [m for m in game["moves"] if m["side"] == side and m["wall"]]
    total_plies = max(game["plies"], 1)
    progress = [m["ply"] / total_plies for m in walls]

    # walls remaining at 0%, 10%, ..., 100% of the game (for the depletion curve)
    curve = []
    for k in range(11):
        placed_so_far = sum(p <= k / 10 for p in progress)
        curve.append(game["walls_start"] - placed_so_far)

    return {
        "used": len(walls),
        "progress": progress,
        "won": game["winner"] == side,
        "ran_out": len(walls) >= game["walls_start"],
        "curve": curve,
    }


def summarize(infos):
    if not infos:
        return [0] + ["-"] * 8

    all_progress = [p for i in infos for p in i["progress"]]
    total_walls = len(all_progress)
    first_walls = [i["progress"][0] for i in infos if i["progress"]]
    wins = sum(i["won"] for i in infos)
    walls_used = sum(i["used"] for i in infos)

    if total_walls:
        early = f"{100 * sum(p < 1 / 3 for p in all_progress) / total_walls:.1f}"
        mid = f"{100 * sum(1 / 3 <= p < 2 / 3 for p in all_progress) / total_walls:.1f}"
        late = f"{100 * sum(p >= 2 / 3 for p in all_progress) / total_walls:.1f}"
    else:
        early = mid = late = "-"

    return [
        len(infos),
        f"{mean(i['used'] for i in infos):.1f}",
        f"{100 * mean(first_walls):.1f}" if first_walls else "-",
        early,
        mid,
        late,
        f"{100 * mean(i['ran_out'] for i in infos):.1f}",
        f"{100 * wins / len(infos):.1f}",
        f"{100 * wins / walls_used:.1f}" if walls_used else "-",
    ]


HEADERS = ["pairing", "agent", "games", "walls/game", "first wall at %", "early %", "mid %",
           "late %", "ran out %", "win %", "wins per 100 walls"]


def main():
    args = make_parser("Wall strategy comparison").parse_args()
    all_games = load_all(args)

    # PART 1 - WALL STATS PER PAIRING AND OVERALL
    pooled = {}   # agent -> wall_info for every game it played
    rows = []
    for (a, b), games in all_games.items():
        if not games:
            continue
        for side, name in (("A", a), ("B", b)):
            infos = [wall_info(g, side) for g in games]
            pooled.setdefault(name, []).extend(infos)
            rows.append([f"{a} vs {b}", name] + summarize(infos))
    for name, infos in pooled.items():
        rows.append(["all", name] + summarize(infos))
    print_table("Wall usage", HEADERS, rows)
    save_csv("wall_usage.csv", HEADERS, rows)

    # PART 2 - WIN RATE BY NUMBER OF WALLS USED
    g_headers = ["agent"] + [f"{lo}-{hi} walls" for lo, hi in GROUPS]
    g_rows = []
    for name, infos in pooled.items():
        row = [name]
        for lo, hi in GROUPS:
            group = [i for i in infos if lo <= i["used"] <= hi]
            if group:
                row.append(f"{100 * mean(i['won'] for i in group):.0f}% (n={len(group)})")
            else:
                row.append("-")
        g_rows.append(row)
    print_table("Win rate by walls used", g_headers, g_rows)
    save_csv("wall_winrate_by_walls.csv", g_headers, g_rows)

    # PART 3 - PLOTS: depletion curve + when walls are placed
    plt = get_pyplot()
    if plt is None or args.no_plots or not pooled:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    xs = [10 * k for k in range(11)]
    for name, infos in pooled.items():
        avg_curve = [mean(i["curve"][k] for i in infos) for k in range(11)]
        axes[0].plot(xs, avg_curve, marker="o", label=name)
        placed = [100 * p for i in infos for p in i["progress"]]
        weights = [1.0 / len(infos)] * len(placed)
        axes[1].hist(placed, bins=10, range=(0, 100), weights=weights,
                     histtype="step", linewidth=2, label=name)

    axes[0].set_title("Wall depletion curve")
    axes[0].set_xlabel("game progress (%)")
    axes[0].set_ylabel("walls remaining (average)")
    axes[0].set_ylim(0, 10.5)
    axes[0].legend(frameon=False)
    axes[1].set_title("When walls are placed")
    axes[1].set_xlabel("game progress (%)")
    axes[1].set_ylabel("walls placed per game")
    axes[1].legend(frameon=False)
    save_plot(fig, "wall_depletion.png")


if __name__ == "__main__":
    main()