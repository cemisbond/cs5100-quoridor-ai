"""
2. Computational Comparison (proposal p.5)

For each agent:
- time per move (mean, median, 95th percentile) in ms
- nodes expanded per decision
        minimax: positions searched (calls to _search)
        mcts:    tree nodes created in the expansion step
        rl:      1 (one forward pass of the network)
- branching factor reduction: legal actions vs the actions the agent actually
      looks at after pruning (pawn moves + walls that cut the opponent's path)
- effective branching factor b* for minimax (Russell & Norvig): the b where
      b + b^2 + ... + b^depth = nodes searched

Note: with --workers > 1 the games share the CPU, so for clean timings run
    python tests/computational_analysis.py --fresh --workers 1

Saves results/computational.csv, results/computational_by_pairing.csv, results/computational.png
"""

import os
import sys
from statistics import mean, median

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_common import get_pyplot, load_all, make_parser, moves_of, print_table, save_csv, save_plot  # noqa: E402

MINIMAX_DEPTH = 2

COLUMNS = ["agent", "moves", "mean ms", "median ms", "p95 ms", "nodes/move",
           "legal", "considered", "reduction %", "b*"]


def effective_branching_factor(nodes, depth):
    # find b with b + b^2 + ... + b^depth = nodes, by binary search
    low, high = 0.0, max(2.0, nodes)
    for _ in range(100):
        b = (low + high) / 2
        if sum(b ** i for i in range(1, depth + 1)) < nodes:
            low = b
        else:
            high = b
    return b


def stats_for(name, moves):
    if not moves:
        return {c: (name if c == "agent" else (0 if c == "moves" else None)) for c in COLUMNS}

    times = sorted(1000 * m["think"] for m in moves)
    searched = [m for m in moves if m["considered"] is not None]   # skips forced / setup moves

    row = {
        "agent": name,
        "moves": len(moves),
        "mean ms": mean(times),
        "median ms": median(times),
        "p95 ms": times[int(0.95 * (len(times) - 1))],
        "nodes/move": None,
        "legal": mean(m["legal"] for m in moves),
        "considered": None,
        "reduction %": None,
        "b*": None,
    }
    if searched:
        row["nodes/move"] = mean(m["nodes"] for m in searched)
        row["legal"] = mean(m["legal"] for m in searched)
        row["considered"] = mean(m["considered"] for m in searched)
        row["reduction %"] = 100 * (1 - row["considered"] / row["legal"])
        if name in ("baseline", "minimax"):
            row["b*"] = effective_branching_factor(row["nodes/move"], MINIMAX_DEPTH)
    return row


def as_text(row):
    out = []
    for c in COLUMNS:
        v = row[c]
        if v is None:
            out.append("-")
        elif isinstance(v, float):
            out.append(f"{v:,.2f}" if c in ("b*", "mean ms", "median ms", "p95 ms") else f"{v:,.1f}")
        else:
            out.append(str(v))
    return out


def main():
    args = make_parser("Computational comparison").parse_args()
    all_games = load_all(args)

    # PART 1 - PER PAIRING
    pooled = {}           # agent -> all its moves over every pairing
    pair_rows = []
    for (a, b), games in all_games.items():
        for side, name in (("A", a), ("B", b)):
            moves = moves_of(games, side)
            pooled.setdefault(name, []).extend(moves)
            pair_rows.append([f"{a} vs {b}"] + as_text(stats_for(name, moves)))

    # PART 2 - PER AGENT (all pairings together)
    summary = [stats_for(name, moves) for name, moves in pooled.items()]
    print_table("Per agent", COLUMNS, [as_text(s) for s in summary])
    save_csv("computational.csv", COLUMNS, [as_text(s) for s in summary])
    print_table("Per pairing", ["pairing"] + COLUMNS, pair_rows)
    save_csv("computational_by_pairing.csv", ["pairing"] + COLUMNS, pair_rows)

    # PART 3 - PLOTS
    plt = get_pyplot()
    if plt is None or args.no_plots:
        return
    names = [s["agent"] for s in summary]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].bar(names, [s["mean ms"] or 0 for s in summary], color="#2a6fb0")
    axes[0].set_yscale("log")
    axes[0].set_title("Time per move (ms, log scale)")

    axes[1].bar(names, [s["nodes/move"] or 0 for s in summary], color="#d9822b")
    axes[1].set_yscale("symlog")
    axes[1].set_title("Nodes expanded per move")

    x = range(len(names))
    axes[2].bar([i - 0.2 for i in x], [s["legal"] or 0 for s in summary], 0.4, color="#bbbbbb", label="legal")
    axes[2].bar(
        [i + 0.2 for i in x],
        [s["considered"] if s["considered"] is not None else float("nan") for s in summary],
        0.4,
        color="#3d9970",
        label="considered",
    )
    axes[2].set_xticks(list(x))
    axes[2].set_xticklabels(names)
    axes[2].set_title("Branching factor at the root")
    axes[2].legend(frameon=False, fontsize=8)
    save_plot(fig, "computational.png")


if __name__ == "__main__":
    main()