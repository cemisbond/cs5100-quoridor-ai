"""
Baseline agents. Every agent only receives the fog-filtered observation dict
(absolute coordinates) and returns an action index. Use them as opponents,
sanity checks, and benchmarks for learned agents.

RandomAgent    uniform over legal moves, places a wall with probability wall_prob
GreedyAgent    walks its shortest path; walls the opponent when losing the race
MinimaxAgent   depth-limited alpha-beta on a determinized state

Agents that need a full state build one from the observation, guessing the
opponent's hidden position from where it was last seen. This determinization
is a deliberate simplification of the imperfect-information game.
"""

from __future__ import annotations

import random
from dataclasses import replace
from typing import Dict, List, Optional

from .engine import (
    N, NUM_CELLS, SETUP, UNREACHABLE, WN, Cell, GameState, RuleConfig,
    action_cell, home_row, is_move_action, path_edges, wall_action, walls_cutting_edge,
)

def legal_from_mask(mask: List[bool]) -> List[int]:
    return [a for a, ok in enumerate(mask) if ok]


class Agent:
    name = "agent"

    def __init__(self) -> None:
        self.player = 0

    def reset(self, player: int) -> None:
        self.player = player

    def act(self, obs: Dict) -> int:
        raise NotImplementedError


class RandomAgent(Agent):
    name = "random"

    def __init__(self, seed: Optional[int] = None, wall_prob: float = 0.25):
        super().__init__()
        self.rng = random.Random(seed)
        self.wall_prob = wall_prob

    def seed(self, seed: int) -> None:
        self.rng.seed(seed)

    def act(self, obs: Dict) -> int:
        legal = legal_from_mask(obs["action_mask"])
        moves = [a for a in legal if is_move_action(a)]
        walls = [a for a in legal if not is_move_action(a)]
        if walls and (not moves or self.rng.random() < self.wall_prob):
            return self.rng.choice(walls)
        return self.rng.choice(moves)


# ---------------------------------------------------------------------------
# Belief helpers shared by the search-based agents
# ---------------------------------------------------------------------------

def _walls_from_obs(obs: Dict):
    walls = []
    for cy in range(WN):
        for cx in range(WN):
            if obs["h_walls"][cy][cx]:
                walls.append((0, cx, cy))
            if obs["v_walls"][cy][cx]:
                walls.append((1, cx, cy))
    return walls


class BeliefAgent(Agent):
    """Tracks the opponent's last known position and builds search states."""

    def __init__(self, rules: Optional[RuleConfig] = None):
        super().__init__()
        self.rules = rules or RuleConfig()
        self.last_seen: Optional[Cell] = None

    def reset(self, player: int) -> None:
        super().reset(player)
        self.last_seen = None

    def _opponent_guess(self, obs: Dict) -> Cell:
        if obs["opponent_position"] is not None:
            self.last_seen = obs["opponent_position"]
            return self.last_seen
        opp = 1 - self.player
        target = self.last_seen or (N // 2, home_row(opp))
        board = obs["board"]
        hidden = [(x, y) for y in range(N) for x in range(N) if board[y][x] == -1]
        if not hidden:
            return target
        walls_only = GameState.from_position([(0, 0), (0, N - 1)], _walls_from_obs(obs))
        dist = walls_only.distance_field(opp)
        reachable = [c for c in hidden if dist[c[1] * N + c[0]] < UNREACHABLE] or hidden
        return min(reachable, key=lambda c: (abs(c[0] - target[0]) + abs(c[1] - target[1]),
                                             dist[c[1] * N + c[0]]))

    def _belief_state(self, obs: Dict) -> GameState:
        me = self.player
        positions = [None, None]
        positions[me] = obs["position"]
        positions[1 - me] = self._opponent_guess(obs)
        walls_left = [0, 0]
        walls_left[me] = obs["walls_left"]
        walls_left[1 - me] = obs["opponent_walls_left"]
        search_rules = replace(self.rules, fog_of_war=False)
        return GameState.from_position(positions, _walls_from_obs(obs), walls_left,
                                       current=me, turn=obs["turn"], rules=search_rules)

    def _setup_action(self, obs: Dict) -> int:
        return (home_row(self.player)) * N + N // 2


def _candidate_walls(s: GameState, mover: int) -> List[int]:
    """Legal walls that cut the opponent's current shortest path."""
    if s.walls_left[mover] <= 0:
        return []
    path = s.shortest_path(1 - mover)
    if path is None:
        return []
    out = set()
    for e in path_edges(path):
        for o, cx, cy in walls_cutting_edge(e):
            if s.wall_is_legal(o, cx, cy, mover):
                out.add(wall_action(o, cx, cy))
    return sorted(out)


class GreedyAgent(BeliefAgent):
    name = "greedy"

    def act(self, obs: Dict) -> int:
        legal = legal_from_mask(obs["action_mask"])
        if obs["phase"] == SETUP:
            a = self._setup_action(obs)
            return a if a in legal else legal[0]
        s = self._belief_state(obs)
        me, opp = self.player, 1 - self.player
        d_me, d_opp = s.path_length(me), s.path_length(opp)
        legal_set = set(legal)

        if d_opp < d_me:   # losing the race: try the wall with the best swing
            best, best_gain = None, 0
            for a in _candidate_walls(s, me):
                if a not in legal_set:
                    continue
                c = s.copy()
                c.step(a, validate=False)
                gain = (c.path_length(opp) - d_opp) - (c.path_length(me) - d_me)
                if gain > best_gain:
                    best, best_gain = a, gain
            if best is not None:
                return best

        dist = s.distance_field(me)
        moves = [a for a in legal if is_move_action(a)]
        return min(moves, key=lambda a: (dist[a], a))


class MinimaxAgent(BeliefAgent):
    name = "minimax"
    WIN = 1000.0

    def __init__(self, depth: int = 2, rules: Optional[RuleConfig] = None):
        super().__init__(rules)
        self.depth = depth
        self.nodes = 0          # positions searched for the last move (for the analysis)
        self.root_size = None   # actions considered at the root for the last move

    def act(self, obs: Dict) -> int:
        self.nodes, self.root_size = 0, None
        legal = legal_from_mask(obs["action_mask"])
        if obs["phase"] == SETUP:
            a = self._setup_action(obs)
            return a if a in legal else legal[0]
        s = self._belief_state(obs)
        me = self.player
        legal_set = set(legal)
        root = [a for a in legal if is_move_action(a) and action_cell(a) != s.pos[1 - me]]
        root += [a for a in _candidate_walls(s, me) if a in legal_set]
        if not root:
            return legal[0]
        self.root_size = len(root)

        best, best_val = root[0], -float("inf")
        alpha, beta = -float("inf"), float("inf")
        for a in self._order(s, root):
            c = s.copy()
            c.step(a, validate=False)
            v = self._search(c, self.depth - 1, alpha, beta, me)
            if v > best_val:
                best, best_val = a, v
            alpha = max(alpha, v)
        return best

    def _order(self, s: GameState, actions: List[int]) -> List[int]:
        dist = s.distance_field(s.current)
        return sorted(actions, key=lambda a: (dist[a] if a < NUM_CELLS else UNREACHABLE, a))

    def _children(self, s: GameState) -> List[int]:
        p = s.current
        moves = [c[1] * N + c[0] for c in s.pawn_moves(p)]
        return self._order(s, moves + _candidate_walls(s, p))

    def _search(self, s: GameState, depth: int, alpha: float, beta: float, root: int) -> float:
        self.nodes += 1
        if s.is_over:
            if s.winner is None:
                return 0.0
            return (self.WIN + depth) if s.winner == root else -(self.WIN + depth)
        if depth <= 0:
            return self.evaluate(s, root)
        maximizing = s.current == root
        value = -float("inf") if maximizing else float("inf")
        for a in self._children(s):
            c = s.copy()
            c.step(a, validate=False)
            v = self._search(c, depth - 1, alpha, beta, root)
            if maximizing:
                value = max(value, v)
                alpha = max(alpha, v)
            else:
                value = min(value, v)
                beta = min(beta, v)
            if alpha >= beta:
                break
        return value

    def evaluate(self, s: GameState, root: int) -> float:
        opp = 1 - root
        score = float(s.path_length(opp) - s.path_length(root))
        score += 0.15 * (s.walls_left[root] - s.walls_left[opp])
        score += 0.5 if s.current == root else -0.5   # tempo
        return score

#CEM & GO AGENT IMPORTS

from .cem_mcts_agent import MCTSAgent

AGENTS = {"random": RandomAgent, "greedy": GreedyAgent, "minimax": MinimaxAgent, "mcts": MCTSAgent}


try:  # the learning agent needs torch; the rest of the package does not
    from .go_learning_agent import LearningAgent
    AGENTS["learning"] = LearningAgent
except ImportError:
    pass


def make_agent(name: str, seed: Optional[int] = None, **kwargs) -> Agent:
    if name not in AGENTS:
        raise ValueError(f"unknown agent {name!r}; choose from {sorted(AGENTS)}")
    if name in ("random", "mcts", "learning"): #SEED IMPLEMENTATION FOR RANDOM, MCTS & LEARNING
        return AGENTS[name](seed=seed, **kwargs)
    return AGENTS[name](**kwargs)
