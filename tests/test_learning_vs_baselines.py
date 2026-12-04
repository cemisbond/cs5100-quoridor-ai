"""Head-to-head: trained LearningAgent (PPO) vs the baseline agents and MCTS.

Run with `pytest tests/test_learning_vs_baselines.py -s` (the -s shows the score
lines) or `python tests/test_learning_vs_baselines.py`. Skipped when there is no
trained checkpoint at models/go_ppo.pt (train one with
`python -m quoridor.go_learning_agent train`).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from quoridor import GreedyAgent, MCTSAgent, MinimaxAgent, RandomAgent  # noqa: E402
from quoridor.go_learning_agent import DEFAULT_CHECKPOINT, LearningAgent  # noqa: E402
from x_match_utils import play_match  # noqa: E402

GAMES = 10

pytestmark = pytest.mark.skipif(not os.path.exists(DEFAULT_CHECKPOINT),
                                reason="no trained checkpoint at models/go_ppo.pt")


def test_learning_vs_random():
    r = play_match(lambda: LearningAgent(), lambda: RandomAgent(seed=0), games=GAMES)
    assert r["A"] >= 8   # a trained agent should beat a random mover


def test_learning_vs_greedy():
    r = play_match(lambda: LearningAgent(), lambda: GreedyAgent(), games=GAMES)
    assert r["A"] + r["B"] + r["draw"] == GAMES   # report only


def test_learning_vs_minimax():
    r = play_match(lambda: LearningAgent(), lambda: MinimaxAgent(depth=2), games=GAMES)
    assert r["A"] + r["B"] + r["draw"] == GAMES   # report only


def test_learning_vs_mcts():
    r = play_match(lambda: LearningAgent(), lambda: MCTSAgent(iterations=256, seed=0), games=GAMES)
    assert r["A"] + r["B"] + r["draw"] == GAMES   # report only


if __name__ == "__main__":
    if not os.path.exists(DEFAULT_CHECKPOINT):
        sys.exit(f"no checkpoint at {DEFAULT_CHECKPOINT}")
    test_learning_vs_random()
    test_learning_vs_greedy()
    test_learning_vs_minimax()
    test_learning_vs_mcts()
    print("ok")
