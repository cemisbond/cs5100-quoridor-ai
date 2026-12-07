"""
Tests for Go's learning agent. Run with `pytest` or `python tests/test_learning_agent.py`.
These use an untrained network, so they check correctness (encoding, masks, legal moves,
training code runs) - not how well it plays.
"""

import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from quoridor import GameState, GreedyAgent, RandomAgent, flip_cell  # noqa: E402
from quoridor.util import make_agent  # noqa: E402
from quoridor.base_agents import _candidate_walls  # noqa: E402
from quoridor.engine import NUM_ACTIONS, WN, RuleConfig, is_wall_action  # noqa: E402
from quoridor.go_learning_agent import (  # noqa: E402
    NUM_FEATURE_PLANES, LearningAgent, PathRunnerAgent, PolicyValueNet, PPOTrainer,
    encode_observation, masked_logits, to_absolute,
)


def random_position(seed, plies=12):
    rng = random.Random(seed)
    s = GameState()
    for _ in range(plies):
        if s.is_over:
            break
        s.step(rng.choice(s.legal_actions()))
    return s


def mirror(s):
    # swap the two players and flip the board upside down
    walls = [(o, cx, WN - 1 - cy) for o, cx, cy in s.walls()]
    return GameState.from_position([flip_cell(s.pos[1]), flip_cell(s.pos[0])], walls,
                                   walls_left=[s.walls_left[1], s.walls_left[0]],
                                   current=1 - s.current, turn=s.turn)


def play(agent_0, agent_1):
    agents = [agent_0, agent_1]
    agents[0].reset(0)
    agents[1].reset(1)
    s = GameState()
    while not s.is_over:
        s.step(agents[s.current].act(s.observation(s.current)))   # step() raises on illegal moves
    return s.winner


def test_mask_matches_legal_actions():
    for seed in range(15):
        s = random_position(seed)
        if s.is_over:
            continue
        p = s.current
        _, mask = encode_observation(s.observation(p), s, prune_walls=False)
        assert sorted(to_absolute(a, p) for a in np.flatnonzero(mask)) == s.legal_actions()


def test_pruned_mask_keeps_moves_and_path_cutting_walls():
    for seed in range(15):
        s = random_position(seed)
        if s.is_over:
            continue
        p = s.current
        _, mask = encode_observation(s.observation(p), s, prune_walls=True)
        legal = s.legal_actions()
        expected = {a for a in legal if not is_wall_action(a)} | (set(_candidate_walls(s, p)) & set(legal))
        assert {to_absolute(a, p) for a in np.flatnonzero(mask)} == expected


def test_both_seats_see_the_same_thing():
    # player 2 in the mirrored position should get exactly the same input as player 1 here
    for seed in range(10):
        s = random_position(seed)
        if s.is_over:
            continue
        m = mirror(s)
        p1, m1 = encode_observation(s.observation(s.current), s)
        p2, m2 = encode_observation(m.observation(m.current), m)
        assert np.allclose(p1, p2) and (m1 == m2).all()


def test_network_output_and_masking():
    net = PolicyValueNet(channels=16, blocks=1)
    logits, value = net(torch.zeros(3, NUM_FEATURE_PLANES, 9, 9))
    assert logits.shape == (3, NUM_ACTIONS) and value.shape == (3,)
    mask = torch.zeros(3, NUM_ACTIONS, dtype=torch.bool)
    mask[:, [4, 13, 100]] = True
    probs = torch.softmax(masked_logits(logits, mask), dim=-1)
    assert torch.allclose(probs.sum(-1), torch.ones(3))
    assert probs[~mask].max() < 1e-6


def test_wall_head_matches_wall_ids():
    # 2x2 conv output at [cy][cx] should be the score of wall centre (cx, cy)
    net = PolicyValueNet(channels=4, blocks=0)
    h = torch.zeros(1, 4, 9, 9)
    h[0, :, 2:4, 5:7] = 1.0              # the 4 cells around wall centre (5, 2)
    with torch.no_grad():
        net.wall_head.weight.fill_(1.0)
        net.wall_head.bias.zero_()
        scores = net.wall_head(h).flatten(1)[0]
    assert int(torch.argmax(scores[:WN * WN])) == 2 * WN + 5


def test_untrained_agent_plays_legal_games():
    net = PolicyValueNet(channels=16, blocks=1)
    for deterministic in (True, False):
        play(LearningAgent(net=net, deterministic=deterministic, seed=0), GreedyAgent())
        play(GreedyAgent(), LearningAgent(net=net, deterministic=deterministic, seed=1))


def test_lookahead_agent_plays_legal_games():
    net = PolicyValueNet(channels=16, blocks=1)
    play(LearningAgent(net=net, lookahead=5), GreedyAgent())
    play(GreedyAgent(), LearningAgent(net=net, lookahead=5))
    agent = make_agent("learning_la", seed=0)   # registered with the trained model
    agent.reset(0)
    s = GameState()
    assert s.is_legal(agent.act(s.observation(0)))


def test_path_runner_beats_random():
    wins = 0
    for g in range(6):
        if g % 2 == 0:
            wins += play(PathRunnerAgent(), RandomAgent(seed=g)) == 0
        else:
            wins += play(RandomAgent(seed=g), PathRunnerAgent()) == 1
    assert wins >= 5


def test_gae():
    trainer = PPOTrainer(gamma=0.5, gae_lambda=1.0, channels=8, blocks=1)
    adv, ret = trainer.compute_gae(rewards=[0.0, 1.0], values=[0.0, 0.0])
    assert np.allclose(ret, [0.5, 1.0])      # lambda = 1 -> plain discounted returns


def test_training_runs_and_saves():
    trainer = PPOTrainer(games_per_iter=4, epochs=1, channels=8, blocks=1, rules=RuleConfig(max_turns=40))
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m.pt")
        trainer.train(path, stages=[("random", 1, 1.0), ("selfplay", 1, 1.0)])
        assert os.path.exists(path) and os.path.exists(os.path.join(d, "m_random.pt"))
        agent = make_agent("learning", seed=0, checkpoint=path)
        agent.reset(0)
        s = GameState()
        assert s.is_legal(agent.act(s.observation(0)))


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
