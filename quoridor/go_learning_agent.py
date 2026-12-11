"""
Go's (Gaurang's) Algorithm: Reinforcement Learning with PPO

The agent is a small CNN with two outputs (policy + value), trained with PPO
(Proximal Policy Optimization). When it plays, it just runs the network once
and picks the best legal action - no tree search like minimax or MCTS.

How it works:
    - Input: the board from the agent's own point of view (env.observation_planes)
      plus 2 extra planes with the BFS distance to the goal for each player
    - Output: a score for each of the 209 actions (81 pawn cells + 128 walls)
      and a value between -1 and 1 (how good the position is for us)
    - Illegal actions are masked out before picking a move
    - Reward: +1 win, -1 loss, 0 draw, plus a small bonus for winning the
      "path race" (shortest path difference) so it learns faster
    - Training in stages: random -> path runner -> greedy -> minimax -> self-play

Commands:
    python -m quoridor.go_learning_agent train
    python -m quoridor.go_learning_agent train --warm-start 30000 --stages greedy
    python -m quoridor.go_learning_agent eval --opponent greedy --games 20

Needs torch and numpy (pip install -e ".[rl]").
"""

from __future__ import annotations

import argparse
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .engine import N, NUM_ACTIONS, SETUP, UNREACHABLE, GameState, RuleConfig, flip_action, is_wall_action
from .env import NUM_PLANES, canonicalize_observation, observation_planes
from .base_agents import (
    Agent, BeliefAgent, GreedyAgent, MinimaxAgent, RandomAgent, _candidate_walls, legal_from_mask,
)

NUM_FEATURE_PLANES = NUM_PLANES + 2       # 8 board planes + my distance + opponent distance
DEFAULT_CHECKPOINT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  "models", "go_ppo.pt")

# Training stages: (opponent, max iterations, win rate needed to move on early)
STAGES = [
    ("random", 10, 0.90),
    ("runner", 25, 0.85),     # only walks its shortest path, never places walls
    ("greedy", 40, 0.75),
    ("minimax", 40, 0.65),    # depth 1 or 2 - "shallow version of our alpha-beta baseline"
    ("mcts", 40, 0.50),       # Cem's MCTS with fewer simulations so training stays fast
    ("selfplay", 30, 1.00),   # 1.0 = never ends early
]


##STATE ENCODING

def distance_plane(state: GameState, player: int, flip: bool) -> np.ndarray:
    # BFS distance from every cell to the player's goal row, scaled to [0, 1]
    dist = np.array(state.distance_field(player), dtype=np.float32).reshape(N, N)
    dist = np.minimum(dist, 20.0) / 20.0      # unreachable cells become 1.0
    if flip:
        dist = dist[::-1].copy()              # player 2 sees the board upside down
    return dist


def encode_observation(obs: Dict, state: GameState, prune_walls: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """
    Turn an observation into network input.
    Everything is flipped for player 2 (canonical view) so one network can play both seats.
    Returns (planes [10, 9, 9], legal action mask [209]).
    """
    p = obs["player"]
    flip = p == 1
    canon = canonicalize_observation(obs)

    planes = np.zeros((NUM_FEATURE_PLANES, N, N), dtype=np.float32)
    planes[:NUM_PLANES] = observation_planes(canon)
    planes[NUM_PLANES] = distance_plane(state, p, flip)
    planes[NUM_PLANES + 1] = distance_plane(state, 1 - p, flip)

    mask = np.array(canon["action_mask"], dtype=bool)

    # Proposal fallback for training time: only keep walls that cut the opponent's
    # shortest path (same wall candidates minimax and MCTS search over)
    if prune_walls and obs["phase"] != SETUP:
        good_walls = set()
        for a in _candidate_walls(state, p):
            good_walls.add(flip_action(a) if flip else a)
        for a in range(N * N, NUM_ACTIONS):          # wall actions start after the 81 cells
            if a not in good_walls:
                mask[a] = False
    return planes, mask


def learner_view(tracker: BeliefAgent, obs: Dict, state: GameState) -> GameState:
    """The state the learner's input is built from.

    Under fog, LearningAgent.act() only has its belief state (opponent at its
    last known / guessed position), so training must encode from the same kind
    of state, or the network learns from information it will not have in play.
    `tracker` is a BeliefAgent reset to the learner's seat; it keeps the
    opponent's last seen position across the game. Without fog it is the true state."""
    if state.rules.fog_of_war and obs["phase"] != SETUP:
        return tracker._belief_state(obs)
    return state


def to_absolute(action: int, player: int) -> int:
    # Network actions are in the canonical view, flip back for player 2
    return flip_action(action) if player == 1 else action


def path_potential(state: GameState, player: int) -> float:
    # Positive when we are ahead in the path race. Used for reward shaping.
    d_me = min(state.path_length(player), UNREACHABLE)
    d_opp = min(state.path_length(1 - player), UNREACHABLE)
    return max(-10, min(10, d_opp - d_me)) / 10.0


##NETWORK

class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        return F.relu(x + self.conv2(F.relu(self.conv1(x))))


class PolicyValueNet(nn.Module):
    """
    Small AlphaZero-style network.
    Policy head is fully convolutional:
        - 1x1 conv gives one score per cell (pawn moves, 81)
        - 2x2 conv gives one score per wall centre, 2 channels for H and V (128)
          the 2x2 window at [cy][cx] covers the 4 cells around wall (cx, cy),
          so the output order already matches the engine's wall ids
    Note: no BatchNorm on purpose - it behaves differently in eval/train mode,
    which messed up the PPO ratio in our first runs.
    """

    def __init__(self, channels: int = 64, blocks: int = 3):
        super().__init__()
        self.channels = channels
        self.blocks = blocks
        self.stem = nn.Sequential(nn.Conv2d(NUM_FEATURE_PLANES, channels, 3, padding=1), nn.ReLU())
        self.trunk = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])

        self.move_head = nn.Conv2d(channels, 1, 1)   # [B, 1, 9, 9] -> 81 pawn moves
        self.wall_head = nn.Conv2d(channels, 2, 2)   # [B, 2, 8, 8] -> 64 H walls + 64 V walls

        self.value_conv = nn.Sequential(nn.Conv2d(channels, 2, 1), nn.ReLU())
        self.value_fc = nn.Sequential(nn.Linear(2 * N * N, 64), nn.ReLU(), nn.Linear(64, 1))

        # Start with almost-uniform policy
        for head in (self.move_head, self.wall_head):
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)

    def forward(self, x):
        h = self.trunk(self.stem(x))
        logits = torch.cat([self.move_head(h).flatten(1), self.wall_head(h).flatten(1)], dim=1)
        value = torch.tanh(self.value_fc(self.value_conv(h).flatten(1))).squeeze(-1)
        return logits, value


def masked_logits(logits, mask):
    # Big negative number instead of -inf so softmax doesn't give NaN
    return logits.masked_fill(~mask, -1e9)


def load_network(path: str) -> Tuple[PolicyValueNet, Dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    net = PolicyValueNet(ckpt["net"]["channels"], ckpt["net"]["blocks"])
    net.load_state_dict(ckpt["model"])
    net.eval()
    return net, ckpt


##AGENTS

class PathRunnerAgent(BeliefAgent):
    """Curriculum opponent from the proposal: always follows its shortest path, never places walls."""
    name = "runner"

    def act(self, obs: Dict) -> int:
        legal = legal_from_mask(obs["action_mask"])
        if obs["phase"] == SETUP:
            a = self._setup_action(obs)
            return a if a in legal else legal[0]
        dist = self._belief_state(obs).distance_field(self.player)
        moves = [a for a in legal if not is_wall_action(a)]
        return min(moves, key=lambda a: (dist[a], a))


class LearningAgent(BeliefAgent):
    name = "learning"
    loaded_nets: Dict[str, Tuple[PolicyValueNet, Dict]] = {}   # so we don't reload the file every game

    def __init__(
        self,
        checkpoint: Optional[str] = None,     # Trained model file - default models/go_ppo.pt
        deterministic: bool = True,           # True = best action, False = sample (used in training)
        prune_walls: Optional[bool] = None,   # None = use whatever the model was trained with
        rules: Optional[RuleConfig] = None,   # Manual Rule Set
        seed: Optional[int] = None,           # Manual RNG Seed Set (only matters when sampling)
        net: Optional[PolicyValueNet] = None, # Pass a network directly (training / tests)
        lookahead: int = 0,                   # 0 = pure PPO; k > 0 = check the top k moves one ply ahead
        race_weight: float = 1.0,             # lookahead score: weight of the path race
        prior_weight: float = 1.0,            # lookahead score: weight of the network's preference
        value_weight: float = 0.0,            # lookahead score: weight of the network's value head
    ):
        super().__init__(rules)
        self.deterministic = deterministic
        self.lookahead = lookahead
        self.race_weight = race_weight
        self.prior_weight = prior_weight
        self.value_weight = value_weight
        self.rng = torch.Generator().manual_seed(seed if seed is not None else random.randrange(2**31))

        self.checkpoint = None                # model file used (None when a net is passed in)
        if net is not None:
            self.net = net
            info = {}
        else:
            path = self.checkpoint = checkpoint or DEFAULT_CHECKPOINT
            if not os.path.exists(path):
                raise FileNotFoundError(f"no model at {path}, train one first")
            if path not in LearningAgent.loaded_nets:
                torch.set_num_threads(1)   # one board at a time, more threads don't help
                LearningAgent.loaded_nets[path] = load_network(path)
            self.net, info = LearningAgent.loaded_nets[path]

        self.prune_walls = prune_walls if prune_walls is not None else info.get("prune_walls", False)

        # Saved after each move (for the analysis scripts)
        self.last_value = None        # network's guess of who is winning
        self.last_policy = None       # probabilities over the 209 actions
        self.nodes = 0                # "nodes expanded" = 1 forward pass per move
        self.root_size = None         # how many actions it chose between

    def seed(self, seed: int) -> None:
        self.rng.manual_seed(seed)

    @torch.no_grad()
    def act(self, obs: Dict) -> int:
        self.nodes, self.root_size = 0, None
        self.last_value, self.last_policy = None, None
        legal = legal_from_mask(obs["action_mask"])
        if len(legal) == 1:
            return legal[0]
        if obs["phase"] == SETUP:
            a = self._setup_action(obs)
            return a if a in legal else legal[0]

        state = self._belief_state(obs)
        planes, mask = encode_observation(obs, state, self.prune_walls)
        logits, value = self.net(torch.from_numpy(planes).unsqueeze(0))
        probs = torch.softmax(masked_logits(logits, torch.from_numpy(mask).unsqueeze(0)), dim=-1)[0]

        self.nodes = 1
        self.root_size = int(mask.sum())
        self.last_value = float(value[0])
        self.last_policy = probs.numpy()

        if self.lookahead > 0:
            return self.look_one_move_ahead(state, probs)

        if self.deterministic:
            a = int(torch.argmax(probs))
        else:
            a = int(torch.multinomial(probs, 1, generator=self.rng))
        return to_absolute(a, self.player)

    # LOOKAHEAD - optional, used by the "learning_la" agent
    def look_one_move_ahead(self, state: GameState, probs) -> int:
        """
        Try the network's top k moves one ply ahead and keep the best one.
        Score = race_weight  * path race after the move (opponent distance - my distance)
              + prior_weight * how much the network likes the move (log probability)
              + value_weight * the network's value of the position for us
        So the network picks WHICH moves to look at, and the score picks among them.
        The weights are tuned in tests/go_tuning_analysis.py. Class defaults: race + prior,
        no value (the value head is still noisy after our short training). The registered
        "learning_la" agent (util.py) uses the tuned setting: lookahead 10, race only (prior 0).
        This is not pure RL anymore - it is "PPO + 1-ply search".
        """
        me, opp = self.player, 1 - self.player
        top = torch.topk(probs, min(self.lookahead, int((probs > 0).sum()))).indices.tolist()

        candidates = []
        for ca in top:
            a = to_absolute(ca, me)
            after = state.copy()
            after.step(a, validate=False)
            if after.winner == me:
                return a                                   # winning move, take it
            candidates.append((ca, a, after))
            self.nodes += 1                                # each candidate position checked

        # value of each position for the OPPONENT (it moves next), one batch for all candidates
        values = [0.0] * len(candidates)
        if self.value_weight:
            planes = [encode_observation(after.observation(opp), after, self.prune_walls)[0]
                      for _, _, after in candidates]
            _, opp_values = self.net(torch.from_numpy(np.stack(planes)))
            values = [-v for v in opp_values.tolist()]     # good for them = bad for us

        best, best_score = None, -float("inf")
        for (ca, a, after), value in zip(candidates, values):
            race = (after.path_length(opp) - after.path_length(me)) / 10.0
            prior = math.log(float(probs[ca]) + 1e-9) / 10.0
            score = self.race_weight * race + self.prior_weight * prior + self.value_weight * value
            if score > best_score:
                best, best_score = a, score
        return best


##PPO TRAINING

class PPOTrainer:

    def __init__(
        self,
        games_per_iter: int = 96,     # games played before each PPO update
        lr: float = 1e-3,
        gamma: float = 0.99,          # discount
        gae_lambda: float = 0.95,     # GAE smoothing
        clip_eps: float = 0.2,        # PPO clip range
        epochs: int = 4,              # passes over the data per update
        minibatch: int = 256,
        value_coef: float = 0.5,
        entropy_coef: float = 0.005,  # small bonus to keep exploring
        shaping_coef: float = 1.0,    # weight of the path-race bonus
        replay_mix: float = 0.5,      # share of games vs older stage opponents (so it doesn't forget)
        opening_plies: int = 4,       # up to 4 random pawn moves at the start of each game
        prune_walls: bool = True,
        channels: int = 64,
        blocks: int = 3,
        rules: Optional[RuleConfig] = None,
        seed: int = 0,
        workers: int = 1,             # processes playing games in parallel (1 = no parallelism)
    ):
        # remembered so each worker process can build its own copy of the trainer
        self.settings = dict(gamma=gamma, shaping_coef=shaping_coef, opening_plies=opening_plies,
                             prune_walls=prune_walls, channels=channels, blocks=blocks, rules=rules)
        self.workers = workers
        self.executor = None
        self.games_per_iter = games_per_iter
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.epochs = epochs
        self.minibatch = minibatch
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.shaping_coef = shaping_coef
        self.replay_mix = replay_mix
        self.opening_plies = opening_plies
        self.prune_walls = prune_walls
        self.rules = rules or RuleConfig()

        self.rng = random.Random(seed)
        torch.manual_seed(seed)
        self.net = PolicyValueNet(channels, blocks)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.pool = []          # old copies of the network for self-play
        self.iteration = 0

    # OPPONENTS
    # Opponents are described by a small tuple ("spec") so the main process can choose
    # them and the worker processes can build them.
    def pick_opponent(self, stage: str, earlier: List[str]) -> Tuple:
        # Sometimes play an earlier stage's opponent so the agent keeps what it learned
        if earlier and self.rng.random() < self.replay_mix:
            stage = self.rng.choice(earlier)
        if stage == "selfplay":
            if not self.pool:
                return ("greedy",)
            # half the time the newest copy, otherwise a random older one
            index = len(self.pool) - 1 if self.rng.random() < 0.5 else self.rng.randrange(len(self.pool))
            return ("selfplay", index, self.rng.randrange(2**31))
        return (stage, self.rng.randrange(2**31))

    def build_opponent(self, spec: Tuple, pool: Dict[int, Dict]) -> Agent:
        stage = spec[0]
        if stage == "random":
            return RandomAgent(seed=spec[1])
        if stage == "runner":
            return PathRunnerAgent(rules=self.rules)
        if stage == "greedy":
            return GreedyAgent(rules=self.rules)
        if stage == "minimax":
            # depth 1 or 2 at random: with only depth 1 the agent learned a trick that
            # beats depth 1 but loses to the depth-2 baseline we actually compare against
            depth = 1 if random.Random(spec[1]).random() < 0.5 else 2
            return MinimaxAgent(depth=depth, rules=self.rules)
        if stage == "mcts":
            from .cem_mcts_agent import MCTSAgent
            return MCTSAgent(iterations=300, seed=spec[1], rules=self.rules)
        if stage == "selfplay":
            old_net = PolicyValueNet(self.net.channels, self.net.blocks)
            old_net.load_state_dict(pool[spec[1]])
            old_net.eval()
            return LearningAgent(net=old_net, deterministic=False, prune_walls=self.prune_walls,
                                 rules=self.rules, seed=spec[2])
        raise ValueError(f"unknown stage {stage}")

    def make_opponent(self, stage: str, earlier: List[str]) -> Agent:
        spec = self.pick_opponent(stage, earlier)
        return self.build_opponent(spec, dict(enumerate(self.pool)))

    def save_to_pool(self):
        self.pool.append({k: v.clone() for k, v in self.net.state_dict().items()})
        self.pool = self.pool[-8:]    # keep the last 8

    # PHASE 1 - PLAY ONE GAME
    @torch.no_grad()
    def play_game(self, opponent: Agent, seat: int) -> Tuple[Dict, int, int]:
        """Learner plays `seat`. Returns (trajectory, result +1/0/-1, walls used)."""
        state = GameState(self.rules)
        opponent.reset(1 - seat)
        tracker = BeliefAgent(self.rules)    # the learner's belief about a hidden opponent
        tracker.reset(seat)

        # random opening so deterministic opponents don't give the same game every time
        for _ in range(self.rng.randint(0, self.opening_plies)):
            moves = [a for a in state.legal_actions() if not is_wall_action(a)]
            state.step(self.rng.choice(moves))

        traj = {"planes": [], "masks": [], "actions": [], "logps": [], "values": [], "rewards": []}
        last_phi = 0.0
        walls_used = 0

        while not state.is_over:
            if state.current != seat:
                state.step(opponent.act(state.observation(state.current)))
                continue

            obs = state.observation(seat)
            planes, mask = encode_observation(obs, learner_view(tracker, obs, state), self.prune_walls)
            logits, value = self.net(torch.from_numpy(planes).unsqueeze(0))
            dist = torch.distributions.Categorical(
                logits=masked_logits(logits, torch.from_numpy(mask).unsqueeze(0)))
            action = dist.sample()

            # Reward shaping: gamma * phi(new state) - phi(old state)
            # (potential-based, so it doesn't change the best policy - Ng et al. 1999)
            phi = path_potential(state, seat)
            if traj["actions"]:
                traj["rewards"][-1] += self.shaping_coef * (self.gamma * phi - last_phi)
            last_phi = phi

            a = int(action)
            traj["planes"].append(planes)
            traj["masks"].append(mask)
            traj["actions"].append(a)
            traj["logps"].append(float(dist.log_prob(action)))
            traj["values"].append(float(value))
            traj["rewards"].append(0.0)
            if is_wall_action(a):
                walls_used += 1
            state.step(to_absolute(a, seat), validate=False)

        # Final reward
        if state.winner is None:
            result = 0
        else:
            result = 1 if state.winner == seat else -1
        if traj["actions"]:
            traj["rewards"][-1] += self.shaping_coef * (0.0 - last_phi) + result
        return traj, result, walls_used

    # PHASE 2 - ADVANTAGES (GAE)
    def compute_gae(self, rewards: List[float], values: List[float]) -> Tuple[np.ndarray, np.ndarray]:
        advantages = np.zeros(len(rewards), dtype=np.float32)
        running = 0.0
        for t in reversed(range(len(rewards))):
            next_value = values[t + 1] if t + 1 < len(rewards) else 0.0   # game over -> 0
            delta = rewards[t] + self.gamma * next_value - values[t]
            running = delta + self.gamma * self.gae_lambda * running
            advantages[t] = running
        returns = advantages + np.array(values, dtype=np.float32)
        return advantages, returns

    # PHASE 3 - PPO UPDATE
    def update(self, trajs: List[Dict]) -> Dict:
        planes, masks, actions, old_logps, advs, rets = [], [], [], [], [], []
        for t in trajs:
            adv, ret = self.compute_gae(t["rewards"], t["values"])
            planes += t["planes"]
            masks += t["masks"]
            actions += t["actions"]
            old_logps += t["logps"]
            advs.append(adv)
            rets.append(ret)

        planes = torch.from_numpy(np.stack(planes))
        masks = torch.from_numpy(np.stack(masks))
        actions = torch.tensor(actions)
        old_logps = torch.tensor(old_logps)
        advs = torch.from_numpy(np.concatenate(advs))
        rets = torch.from_numpy(np.concatenate(rets))
        advs = (advs - advs.mean()) / (advs.std() + 1e-8)     # normalize advantages

        n = len(actions)
        totals = {"policy": 0.0, "value": 0.0, "entropy": 0.0}
        steps = 0
        for _ in range(self.epochs):
            order = torch.randperm(n)
            for start in range(0, n, self.minibatch):
                idx = order[start:start + self.minibatch]
                logits, values = self.net(planes[idx])
                dist = torch.distributions.Categorical(logits=masked_logits(logits, masks[idx]))
                ratio = torch.exp(dist.log_prob(actions[idx]) - old_logps[idx])

                # Clipped PPO objective
                unclipped = ratio * advs[idx]
                clipped = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advs[idx]
                policy_loss = -torch.min(unclipped, clipped).mean()
                value_loss = F.mse_loss(values, rets[idx])
                entropy = dist.entropy().mean()
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.opt.step()

                totals["policy"] += policy_loss.item()
                totals["value"] += value_loss.item()
                totals["entropy"] += entropy.item()
                steps += 1
        return {k: v / max(steps, 1) for k, v in totals.items()}

    # OPTIONAL - WARM START
    def warm_start(self, samples: int = 30000, epochs: int = 6):
        """
        Learn to copy the depth-2 minimax agent before PPO (like AlphaGo used supervised
        learning first). Pure PPO never beat greedy for us, this gets it started.
        15% of moves are random so it also sees positions minimax wouldn't play into.
        """
        X, M, A, Z = [], [], [], []
        game = 0
        while len(A) < samples:
            seat = game % 2
            teacher = MinimaxAgent(depth=2, rules=self.rules)
            opponent = self.make_opponent(["greedy", "minimax", "runner", "random"][game % 4], [])
            game += 1
            agents = [None, None]
            agents[seat], agents[1 - seat] = teacher, opponent
            agents[0].reset(0)
            agents[1].reset(1)
            tracker = BeliefAgent(self.rules)   # what the student would believe (matters under fog)
            tracker.reset(seat)

            state = GameState(self.rules)
            first = len(A)
            while not state.is_over:
                p = state.current
                obs = state.observation(p)
                if self.rng.random() < 0.15:
                    state.step(self.rng.choice(legal_from_mask(obs["action_mask"])))
                    continue
                a = agents[p].act(obs)
                if p == seat:
                    planes, mask = encode_observation(obs, learner_view(tracker, obs, state), self.prune_walls)
                    target = to_absolute(a, p)      # flipping twice gives back the action
                    mask[target] = True
                    X.append(planes)
                    M.append(mask)
                    A.append(target)
                state.step(a)
            result = 0.0 if state.winner is None else (1.0 if state.winner == seat else -1.0)
            Z += [result] * (len(A) - first)

        X, M = torch.from_numpy(np.stack(X)), torch.from_numpy(np.stack(M))
        A, Z = torch.tensor(A), torch.tensor(Z, dtype=torch.float32)
        for ep in range(epochs):
            order = torch.randperm(len(A))
            correct = 0
            for start in range(0, len(A), self.minibatch):
                idx = order[start:start + self.minibatch]
                logits, values = self.net(X[idx])
                logits = masked_logits(logits, M[idx])
                loss = F.cross_entropy(logits, A[idx]) + self.value_coef * F.mse_loss(values, Z[idx])
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
                correct += int((logits.argmax(-1) == A[idx]).sum())
            print(f"[warm start] epoch {ep + 1}/{epochs}  copies minimax {correct / len(A):.0%} of the time")
        self.save_to_pool()

    # PLAY ONE BATCH OF GAMES (one PPO iteration)
    def collect(self, stage: str, earlier: List[str]):
        # the main process decides every game: (opponent, learner seat, random seed)
        jobs = [(self.pick_opponent(stage, earlier), g % 2, self.rng.randrange(2**31))
                for g in range(self.games_per_iter)]

        if self.workers <= 1:
            pool = dict(enumerate(self.pool))
            return [(job[0][0],) + self.play_job(job, pool) for job in jobs]

        # parallel: split the games into one chunk per worker, send the current weights along
        if self.executor is None:
            # "spawn" = how Windows starts processes; using it everywhere keeps behaviour the same.
            # The worker functions are taken from the package module so they pickle by name
            # even when this file is run with `python -m quoridor.go_learning_agent`.
            import multiprocessing
            from . import go_learning_agent as module
            self._worker_play = module._worker_play
            self.executor = ProcessPoolExecutor(max_workers=self.workers,
                                                mp_context=multiprocessing.get_context("spawn"),
                                                initializer=module._worker_start,
                                                initargs=(self.settings,))
        weights = {k: v.cpu() for k, v in self.net.state_dict().items()}
        chunks = [jobs[w::self.workers] for w in range(self.workers)]
        futures = []
        for chunk in chunks:
            if chunk:
                needed = {spec[1]: self.pool[spec[1]] for spec, _, _ in chunk if spec[0] == "selfplay"}
                futures.append((chunk, self.executor.submit(self._worker_play, weights, needed, chunk)))
        out = []
        for chunk, f in futures:
            for job, game in zip(chunk, f.result()):
                out.append((job[0][0],) + game)      # (opponent type, trajectory, result, walls)
        return out

    def play_job(self, job, pool):
        spec, seat, seed = job
        self.rng.seed(seed)                 # same game no matter which process plays it
        return self.play_game(self.build_opponent(spec, pool), seat)

    # TRAINING LOOP
    def train(self, out_path: str = DEFAULT_CHECKPOINT, stages=STAGES, hours: Optional[float] = None):
        """Run the stages in order. With `hours`, stop cleanly once the time is up."""
        names = [s[0] for s in STAGES]
        deadline = None if hours is None else time.time() + 3600 * hours
        stem, ext = os.path.splitext(out_path)
        try:
            for stage, max_iters, promote_at in stages:
                earlier = names[:names.index(stage)]
                recent = []
                for i in range(max_iters):
                    if deadline is not None and time.time() > deadline:
                        print("time is up - stopping")
                        return
                    t0 = time.time()

                    games = self.collect(stage, earlier)
                    trajs = [traj for _, traj, _, _ in games if traj["actions"]]
                    walls = [used for _, _, _, used in games]
                    losses = self.update(trajs)
                    self.iteration += 1

                    # win rate only against THIS stage's opponent (replay games vs older,
                    # easier opponents would make it look better than it is)
                    stage_type = "greedy" if stage == "selfplay" and not self.pool else stage
                    results = [r for opp, _, r, _ in games if opp == stage_type] or [r for _, _, r, _ in games]
                    win_rate = sum(r == 1 for r in results) / len(results)
                    recent = (recent + [win_rate])[-3:]
                    print(f"[{self.iteration:3d}] {stage:<8} win {win_rate:.2f}  walls {np.mean(walls):.1f}  "
                          f"policy {losses['policy']:+.3f}  value {losses['value']:.3f}  "
                          f"entropy {losses['entropy']:.2f}  ({time.time() - t0:.0f}s)", flush=True)

                    if stage == "selfplay" and self.iteration % 5 == 0:
                        self.save_to_pool()
                    self.save(out_path)

                    # move on early if it is winning enough (average of the last 3 iterations)
                    if len(recent) == 3 and np.mean(recent) >= promote_at:
                        print(f"  -> passed '{stage}' stage")
                        break

                # keep a copy after each stage, since a later stage can make it worse
                # (the minimax stage learned a trick that only works on depth 1, and
                # self-play made it worse) - we evaluate these and pick the best one
                self.save(f"{stem}_{stage}{ext or '.pt'}")
                self.save_to_pool()
        finally:
            if self.executor is not None:
                self.executor.shutdown()
                self.executor = None

    def load(self, path: str):
        """Continue training from a saved model (e.g. models/go_ppo.pt)."""
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.net.load_state_dict(ckpt["model"])
        self.iteration = ckpt.get("iteration", 0)
        self.save_to_pool()           # the starting model is the first self-play opponent

    def save(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save({
            "model": self.net.state_dict(),
            "net": {"channels": self.net.channels, "blocks": self.net.blocks},
            "prune_walls": self.prune_walls,
            "iteration": self.iteration,
        }, path)


##PARALLEL WORKERS
# These live at module level so each worker process (also on Windows) can import them.
_worker_trainer = None


def _worker_start(settings):
    global _worker_trainer
    torch.set_num_threads(1)              # one core per worker
    _worker_trainer = PPOTrainer(**settings)


def _worker_play(weights, pool, jobs):
    _worker_trainer.net.load_state_dict(weights)
    _worker_trainer.net.eval()
    return [_worker_trainer.play_job(job, pool) for job in jobs]


##EVALUATION

def evaluate(checkpoint: str, opponent: str, games: int = 20, seed: int = 0) -> Dict:
    """Trained agent (best action) vs another agent, 2 random opening moves per game."""
    from .util import make_agent, play_game

    wins = losses = draws = walls = 0
    think = 0.0
    moves = 0
    for g in range(games):
        seat = g % 2
        agents = [None, None]
        agents[seat] = LearningAgent(checkpoint=checkpoint)
        agents[1 - seat] = make_agent(opponent, seed=seed + g)

        state, log = play_game(agents, None, 2, random.Random(seed + g))
        mine = [m for m in log if m["player"] == seat]
        think += sum(m["think"] for m in mine)
        moves += len(mine)
        walls += sum(m["wall"] for m in mine)

        if state.winner is None:
            draws += 1
        elif state.winner == seat:
            wins += 1
        else:
            losses += 1

    print(f"learning vs {opponent}, {games} games: W {wins} / L {losses} / D {draws}, "
          f"{walls / games:.1f} walls/game, {1000 * think / max(moves, 1):.2f} ms/move")
    return {"wins": wins, "losses": losses, "draws": draws}


def main():
    ap = argparse.ArgumentParser(description="Train or evaluate Go's PPO agent")
    sub = ap.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train")
    tr.add_argument("--out", default=DEFAULT_CHECKPOINT)
    tr.add_argument("--games-per-iter", type=int, default=96)
    tr.add_argument("--warm-start", type=int, default=0, help="copy N minimax moves before PPO")
    tr.add_argument("--stages", nargs="+", default=[s[0] for s in STAGES], help="which stages to run")
    tr.add_argument("--full-walls", action="store_true", help="allow all 128 walls (no pruning)")
    tr.add_argument("--resume", default=None, help="start from a trained model, e.g. models/go_ppo.pt")
    tr.add_argument("--workers", type=int, default=1, help="games played in parallel (e.g. 20)")
    tr.add_argument("--hours", type=float, default=None, help="stop after this many hours")
    tr.add_argument("--iters", type=int, default=None, help="max iterations per stage (default: see STAGES)")
    tr.add_argument("--lr", type=float, default=1e-3, help="use ~3e-4 when continuing from a model")

    ev = sub.add_parser("eval")
    ev.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ev.add_argument("--opponent", default="greedy")
    ev.add_argument("--games", type=int, default=20)

    args = ap.parse_args()
    if args.cmd == "train":
        trainer = PPOTrainer(games_per_iter=args.games_per_iter, prune_walls=not args.full_walls,
                             lr=args.lr, workers=args.workers)
        if args.resume:
            trainer.load(args.resume)
        if args.warm_start:
            trainer.warm_start(args.warm_start)
        stages = [(name, args.iters or iters, promote) for name, iters, promote in STAGES if name in args.stages]
        trainer.train(args.out, stages, hours=args.hours)
    else:
        evaluate(args.checkpoint, args.opponent, args.games)


if __name__ == "__main__":
    main()
