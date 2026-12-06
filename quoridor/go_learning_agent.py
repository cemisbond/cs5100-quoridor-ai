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
import os
import random
import time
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
    ("minimax", 40, 0.65),    # depth 1 - "shallow version of our alpha-beta baseline"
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
    ):
        super().__init__(rules)
        self.deterministic = deterministic
        self.rng = torch.Generator().manual_seed(seed if seed is not None else random.randrange(2**31))

        if net is not None:
            self.net = net
            info = {}
        else:
            path = checkpoint or DEFAULT_CHECKPOINT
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

        if self.deterministic:
            a = int(torch.argmax(probs))
        else:
            a = int(torch.multinomial(probs, 1, generator=self.rng))
        return to_absolute(a, self.player)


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
    ):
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
    def make_opponent(self, stage: str, earlier: List[str]) -> Agent:
        # Sometimes play an earlier stage's opponent so the agent keeps what it learned
        if earlier and self.rng.random() < self.replay_mix:
            stage = self.rng.choice(earlier)

        if stage == "random":
            return RandomAgent(seed=self.rng.randrange(2**31))
        if stage == "runner":
            return PathRunnerAgent(rules=self.rules)
        if stage == "greedy":
            return GreedyAgent(rules=self.rules)
        if stage == "minimax":
            return MinimaxAgent(depth=1, rules=self.rules)
        if stage == "selfplay":
            if not self.pool:
                return GreedyAgent(rules=self.rules)
            # half the time the newest copy, otherwise a random older one
            weights = self.pool[-1] if self.rng.random() < 0.5 else self.rng.choice(self.pool)
            old_net = PolicyValueNet(self.net.channels, self.net.blocks)
            old_net.load_state_dict(weights)
            old_net.eval()
            return LearningAgent(net=old_net, deterministic=False, prune_walls=self.prune_walls,
                                 rules=self.rules, seed=self.rng.randrange(2**31))
        raise ValueError(f"unknown stage {stage}")

    def save_to_pool(self):
        self.pool.append({k: v.clone() for k, v in self.net.state_dict().items()})
        self.pool = self.pool[-8:]    # keep the last 8

    # PHASE 1 - PLAY ONE GAME
    @torch.no_grad()
    def play_game(self, opponent: Agent, seat: int) -> Tuple[Dict, int, int]:
        """Learner plays `seat`. Returns (trajectory, result +1/0/-1, walls used)."""
        state = GameState(self.rules)
        opponent.reset(1 - seat)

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

            planes, mask = encode_observation(state.observation(seat), state, self.prune_walls)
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
                    planes, mask = encode_observation(obs, state, self.prune_walls)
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

    # TRAINING LOOP
    def train(self, out_path: str = DEFAULT_CHECKPOINT, stages=STAGES):
        names = [s[0] for s in STAGES]
        for stage, max_iters, promote_at in stages:
            earlier = names[:names.index(stage)]
            recent = []
            for i in range(max_iters):
                t0 = time.time()

                # play games, learner seat alternates
                trajs, results, walls = [], [], []
                for g in range(self.games_per_iter):
                    traj, result, used = self.play_game(self.make_opponent(stage, earlier), seat=g % 2)
                    if traj["actions"]:
                        trajs.append(traj)
                    results.append(result)
                    walls.append(used)
                losses = self.update(trajs)
                self.iteration += 1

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
            stem, ext = os.path.splitext(out_path)
            self.save(f"{stem}_{stage}{ext or '.pt'}")
            
            self.save_to_pool()

    def save(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save({
            "model": self.net.state_dict(),
            "net": {"channels": self.net.channels, "blocks": self.net.blocks},
            "prune_walls": self.prune_walls,
            "iteration": self.iteration,
        }, path)


##EVALUATION

def evaluate(checkpoint: str, opponent: str, games: int = 20, seed: int = 0) -> Dict:
    """Trained agent (best action) vs another agent, 2 random opening moves per game."""
    from .util import make_agent, play_opening

    wins = losses = draws = walls = 0
    think = 0.0
    moves = 0
    for g in range(games):
        seat = g % 2
        agents = [None, None]
        agents[seat] = LearningAgent(checkpoint=checkpoint)
        agents[1 - seat] = make_agent(opponent, seed=seed + g)
        agents[0].reset(0)
        agents[1].reset(1)

        state = GameState()
        play_opening(state, 2, random.Random(seed + g))
        while not state.is_over:
            p = state.current
            t0 = time.perf_counter()
            a = agents[p].act(state.observation(p))
            if p == seat:
                think += time.perf_counter() - t0
                moves += 1
                walls += is_wall_action(a)
            state.step(a)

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

    ev = sub.add_parser("eval")
    ev.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ev.add_argument("--opponent", default="greedy")
    ev.add_argument("--games", type=int, default=20)

    args = ap.parse_args()
    if args.cmd == "train":
        trainer = PPOTrainer(games_per_iter=args.games_per_iter, prune_walls=not args.full_walls)
        if args.warm_start:
            trainer.warm_start(args.warm_start)
        trainer.train(args.out, [s for s in STAGES if s[0] in args.stages])
    else:
        evaluate(args.checkpoint, args.opponent, args.games)


if __name__ == "__main__":
    main()
