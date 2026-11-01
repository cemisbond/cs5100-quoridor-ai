"""Environment and agent tests. Run with `pytest` or `python tests/test_env_agents.py`."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quanridor import (  # noqa: E402
    GameState, GreedyAgent, MinimaxAgent, QuanridorEnv, RandomAgent, RuleConfig,
    SingleAgentEnv, move_action, observation_planes,
)
from quanridor.agents import legal_from_mask  # noqa: E402
from quanridor.env import NUM_PLANES  # noqa: E402


def play(agents, rules=None):
    s = GameState(rules)
    agents[0].reset(0)
    agents[1].reset(1)
    while not s.is_over:
        s.step(agents[s.current].act(s.observation(s.current)))
    return s


def test_env_selfplay_loop_and_zero_sum_rewards():
    env = QuanridorEnv()
    agent = RandomAgent(seed=1)
    for _ in range(5):
        obs, info = env.reset()
        done = False
        while not done:
            obs, reward, terminated, truncated, info = env.step(agent.act(obs))
            done = terminated or truncated
        assert sum(info["rewards"]) == 0
        assert terminated != truncated


def test_canonical_view_mirrors_player_1():
    env = QuanridorEnv(RuleConfig(choose_start=False), canonical=True)
    env.reset()
    env.step(move_action(4, 1))                 # player 0 moves up (absolute)
    obs = env.observe(1)
    assert obs["position"] == (4, 0)            # player 1 sees itself at the bottom
    assert obs["board"][0][4] == 1
    env.step(move_action(4, 1))                 # player 1 moves "up" in its own frame
    assert env.state.pos[1] == (4, 7)           # which is down in absolute terms
    legal = legal_from_mask(env.observe(0)["action_mask"])
    assert legal == env.legal_actions()


def test_single_agent_env_runs_against_greedy():
    env = SingleAgentEnv(GreedyAgent(), agent_player=1)
    agent = RandomAgent(seed=3)
    agent.reset(1)
    obs, _ = env.reset(seed=3)
    done = False
    while not done:
        obs, reward, terminated, truncated, info = env.step(agent.act(obs))
        done = terminated or truncated
    assert reward in (-1.0, 0.0, 1.0)


def test_observation_planes_shape():
    planes = observation_planes(GameState().observation(0))
    shape = getattr(planes, "shape", None) or (len(planes), len(planes[0]), len(planes[0][0]))
    assert tuple(shape) == (NUM_PLANES, 9, 9)


def test_greedy_beats_random():
    wins = 0
    for g in range(10):
        seat = g % 2
        agents = [None, None]
        agents[seat] = GreedyAgent()
        agents[1 - seat] = RandomAgent(seed=g)
        if play(agents).winner == seat:
            wins += 1
    assert wins >= 8


def test_minimax_returns_legal_actions_and_finishes():
    s = play([MinimaxAgent(depth=2), GreedyAgent()])
    assert s.is_over


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
