"""Head-to-head: MinimaxAgent vs GreedyAgent.

Run with `pytest tests/test_minimax_vs_greedy.py -s` (the -s shows the score
line) or `python tests/test_minimax_vs_greedy.py`. Copy this file as a template
for MCTS / learning-agent comparisons.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from quoridor import GreedyAgent, MinimaxAgent, RuleConfig  # noqa: E402
from match_utils import play_match  # noqa: E402

GAMES = 10


def test_minimax_vs_greedy_classic():
    r = play_match(lambda: MinimaxAgent(depth=2), lambda: GreedyAgent(), games=GAMES)
    # Report only: depth-2 minimax does not reliably beat greedy (it lost 4-6 in
    # the first run), so a win-rate assertion here would be wrong.
    assert r["A"] + r["B"] + r["draw"] == GAMES


def test_minimax_vs_greedy_fog():
    rules = RuleConfig(fog_of_war=True)
    r = play_match(lambda: MinimaxAgent(depth=2, rules=rules),
                   lambda: GreedyAgent(rules=rules), games=GAMES, rules=rules)
    assert r["A"] + r["B"] + r["draw"] == GAMES  # fog: report only, no winner assertion


if __name__ == "__main__":
    test_minimax_vs_greedy_classic()
    test_minimax_vs_greedy_fog()
    print("ok")
