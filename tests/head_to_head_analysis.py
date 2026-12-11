"""
1. Win Rate Percentage (proposal p.5)

Head-to-head win rate for each pairing (100 games, starting player alternates).
Also shows the win rate when moving first vs second, since moving first is an
advantage in Quoridor.

    python tests/head_to_head_analysis.py
    python tests/head_to_head_analysis.py --games 20 --workers 4

Also prints a win-rate matrix: cell (row, column) = the row agent's win % against
the column agent (draws count as not won, so a cell and its mirror can sum to
less than 100).

Saves results/head_to_head.csv, results/head_to_head_overall.csv, results/head_to_head_matrix.csv,
results/head_to_head.png, results/head_to_head_matrix.png
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_common import ci95, get_pyplot, load_all, make_parser, print_table, save_csv, save_plot  # noqa: E402


def main():
    args = make_parser("Head-to-head win rates").parse_args()
    all_games = load_all(args)

    # PART 1 - WIN RATE PER PAIRING
    rows = []
    for (a, b), games in all_games.items():
        if not games:
            continue
        n = len(games)
        avg_plies = sum(g["plies"] for g in games) / n
        draws = sum(g["winner"] is None for g in games)

        for side, name in (("A", a), ("B", b)):
            wins = sum(g["winner"] == side for g in games)
            low, high = ci95(wins, n)

            # A moves first when it is in seat 0, B moves first when A is in seat 1
            went_first = [g for g in games if (g["a_seat"] == 0) == (side == "A")]
            went_second = [g for g in games if (g["a_seat"] == 0) != (side == "A")]
            first_wins = sum(g["winner"] == side for g in went_first)
            second_wins = sum(g["winner"] == side for g in went_second)

            rows.append([f"{a} vs {b}", name, n, wins, draws,
                         f"{100 * wins / n:.1f}", f"{100 * low:.1f}-{100 * high:.1f}",
                         f"{100 * first_wins / max(len(went_first), 1):.1f}",
                         f"{100 * second_wins / max(len(went_second), 1):.1f}",
                         f"{avg_plies:.1f}"])

    headers = ["pairing", "agent", "games", "wins", "draws", "win %", "95% CI",
               "win % 1st", "win % 2nd", "avg plies"]
    print_table("Win rate per pairing", headers, rows)
    save_csv("head_to_head.csv", headers, rows)

    # PART 2 - OVERALL WIN RATE (all pairings an agent played in)
    totals = {}   # name -> [wins, draws, games]
    for (a, b), games in all_games.items():
        if not games:
            continue
        for side, name in (("A", a), ("B", b)):
            t = totals.setdefault(name, [0, 0, 0])
            t[0] += sum(g["winner"] == side for g in games)
            t[1] += sum(g["winner"] is None for g in games)
            t[2] += len(games)

    overall = []
    for name, (wins, draws, n) in totals.items():
        low, high = ci95(wins, n)
        overall.append([name, n, wins, draws, n - wins - draws,
                        f"{100 * wins / n:.1f}", f"{100 * low:.1f}-{100 * high:.1f}"])
    overall.sort(key=lambda r: -float(r[5]))
    o_headers = ["agent", "games", "wins", "draws", "losses", "win %", "95% CI"]
    print_table("Overall win rate", o_headers, overall)
    save_csv("head_to_head_overall.csv", o_headers, overall)

    # PART 3 - WIN-RATE MATRIX (row agent's win % vs column agent), agents in overall-rank order
    order = [r[0] for r in overall]
    matrix = {}   # (row agent, column agent) -> win %
    for (a, b), games in all_games.items():
        if not games:
            continue
        n = len(games)
        matrix[(a, b)] = 100 * sum(g["winner"] == "A" for g in games) / n
        matrix[(b, a)] = 100 * sum(g["winner"] == "B" for g in games) / n
    m_headers = ["agent \\ vs"] + order + ["overall"]
    m_rows = []
    for row in order:
        cells = ["-" if row == col else
                 (f"{matrix[(row, col)]:.0f}" if (row, col) in matrix else "") for col in order]
        m_rows.append([row] + cells + [f"{100 * totals[row][0] / totals[row][2]:.1f}"])
    print_table("Win-rate matrix (row agent's win % vs column agent)", m_headers, m_rows)
    save_csv("head_to_head_matrix.csv", m_headers, m_rows)

    # PART 4 - PLOTS
    plt = get_pyplot()
    if plt is None or args.no_plots:
        return
    plot_matrix(plt, order, matrix)

    # stacked bar per pairing
    labels, a_pct, draw_pct, b_pct = [], [], [], []
    for (a, b), games in all_games.items():
        if not games:
            continue
        n = len(games)
        labels.append(f"{a}\nvs\n{b}")
        a_pct.append(100 * sum(g["winner"] == "A" for g in games) / n)
        draw_pct.append(100 * sum(g["winner"] is None for g in games) / n)
        b_pct.append(100 * sum(g["winner"] == "B" for g in games) / n)

    if not labels:
        return

    fig, ax = plt.subplots(figsize=(2 + 1.6 * len(labels), 4))
    x = range(len(labels))
    ax.bar(x, a_pct, color="#2a6fb0", label="first agent wins")
    ax.bar(x, draw_pct, bottom=a_pct, color="#bbbbbb", label="draw")
    ax.bar(x, b_pct, bottom=[p + d for p, d in zip(a_pct, draw_pct)], color="#d9822b",
           label="second agent wins")
    for i in x:
        if a_pct[i] > 5:
            ax.text(i, a_pct[i] / 2, f"{a_pct[i]:.0f}%", ha="center", va="center", color="white")
        if b_pct[i] > 5:
            ax.text(i, 100 - b_pct[i] / 2, f"{b_pct[i]:.0f}%", ha="center", va="center", color="white")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("% of games")
    ax.set_ylim(0, 100)
    ax.set_title("Head-to-head results")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3, frameon=False, fontsize=8)
    save_plot(fig, "head_to_head.png")


def plot_matrix(plt, order, matrix):
    """Heatmap of the win-rate matrix: blue = row agent wins, orange = row agent loses."""
    k = len(order)
    if k < 2:
        return
    data = [[matrix.get((r, c), float("nan")) if r != c else float("nan") for c in order] for r in order]
    fig, ax = plt.subplots(figsize=(1.1 * k + 2, 1.0 * k + 1))
    im = ax.imshow(data, cmap="RdBu", vmin=0, vmax=100)
    for i, r in enumerate(order):
        for j, c in enumerate(order):
            if r == c:
                ax.text(j, i, "-", ha="center", va="center", color="#888888")
            elif (r, c) in matrix:
                v = matrix[(r, c)]
                ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                        color="white" if abs(v - 50) > 30 else "black")
    ax.set_xticks(range(k))
    ax.set_xticklabels(order, rotation=30, ha="right")
    ax.set_yticks(range(k))
    ax.set_yticklabels(order)
    ax.set_xlabel("opponent")
    ax.set_ylabel("agent")
    ax.set_title("Win rate % (row agent vs column agent)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save_plot(fig, "head_to_head_matrix.png")


if __name__ == "__main__":
    main()