"""
Environment wrappers for agent development.

QuoridorEnv     two-player, turn-based, Gymnasium-style signatures; good for self-play.
SingleAgentEnv   one learning agent against a fixed opponent policy.

Both follow reset() -> (obs, info) and step(a) -> (obs, reward, terminated,
truncated, info) without depending on gymnasium. Observations are the
fog-filtered dicts from GameState.observation(); use observation_planes()
to turn one into a (C, 9, 9) tensor.

canonical=True gives every player a "bottom-up" view: player 1's
observation is mirrored so their pawn starts on row 0 and heads for row 8,
and actions are interpreted in that mirrored frame. One policy can then
play both seats.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .engine import (
    N, NUM_ACTIONS, OVER, SETUP, GameState, RuleConfig, flip_action, flip_cell,
)
from .render import render_ascii

NUM_PLANES = 8
PLANE_NAMES = (
    "own_pawn", "opponent_pawn", "visible", "h_walls", "v_walls",
    "own_walls_left", "opponent_walls_left", "setup_phase",
)


def canonicalize_observation(obs: Dict) -> Dict:
    """Mirror player 1's observation so every player 'moves up'. Player 0 is unchanged."""
    out = dict(obs)
    out["canonical"] = True
    if obs["player"] == 0:
        return out
    out["board"] = [list(row) for row in obs["board"][::-1]]
    out["h_walls"] = [list(row) for row in obs["h_walls"][::-1]]
    out["v_walls"] = [list(row) for row in obs["v_walls"][::-1]]
    out["position"] = flip_cell(obs["position"]) if obs["position"] is not None else None
    opp = obs["opponent_position"]
    out["opponent_position"] = flip_cell(opp) if opp is not None else None
    mask = obs["action_mask"]
    out["action_mask"] = [mask[flip_action(a)] for a in range(NUM_ACTIONS)]
    return out


def observation_planes(obs: Dict, max_walls: int = 10):
    """Encode an observation as NUM_PLANES x 9 x 9 (numpy float32 if available)."""
    planes = [[[0.0] * N for _ in range(N)] for _ in range(NUM_PLANES)]
    board = obs["board"]
    denom = float(max(max_walls, 1))
    for y in range(N):
        for x in range(N):
            v = board[y][x]
            if v == 1:
                planes[0][y][x] = 1.0
            elif v == 2:
                planes[1][y][x] = 1.0
            if v != -1:
                planes[2][y][x] = 1.0
    for cy in range(N - 1):
        for cx in range(N - 1):
            planes[3][cy][cx] = float(obs["h_walls"][cy][cx])
            planes[4][cy][cx] = float(obs["v_walls"][cy][cx])
    own = obs["walls_left"] / denom
    opp = obs["opponent_walls_left"] / denom
    setup = 1.0 if obs["phase"] == SETUP else 0.0
    for y in range(N):
        for x in range(N):
            planes[5][y][x] = own
            planes[6][y][x] = opp
            planes[7][y][x] = setup
    try:
        import numpy as np
        return np.asarray(planes, dtype=np.float32)
    except ImportError:
        return planes


class QuoridorEnv:
    """Two-player environment. step() acts for whoever is to move."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, rules: Optional[RuleConfig] = None, canonical: bool = False):
        self.rules = rules or RuleConfig()
        self.canonical = canonical
        self.state = GameState(self.rules)

    @property
    def current_player(self) -> int:
        return self.state.current

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[Dict, Dict]:
        # The rules are deterministic; seed is accepted for API compatibility.
        self.state = GameState(self.rules)
        return self.observe(self.state.current), self._info((0.0, 0.0))

    def observe(self, player: int) -> Dict:
        obs = self.state.observation(player)
        return canonicalize_observation(obs) if self.canonical else obs

    def legal_actions(self) -> List[int]:
        acts = self.state.legal_actions()
        if self.canonical and self.state.current == 1:
            return sorted(flip_action(a) for a in acts)
        return acts

    def step(self, action: int):
        p = self.state.current
        a = flip_action(action) if (self.canonical and p == 1) else action
        self.state.step(a)  # raises IllegalActionError
        rewards = self._rewards()
        terminated = self.state.is_over and self.state.end_reason != "max_turns"
        truncated = self.state.is_over and self.state.end_reason == "max_turns"
        obs = self.observe(self.state.current if not self.state.is_over else 1 - p)
        return obs, rewards[p], terminated, truncated, self._info(rewards)

    def _rewards(self) -> Tuple[float, float]:
        if not self.state.is_over or self.state.winner is None:
            return (0.0, 0.0)
        return (1.0, -1.0) if self.state.winner == 0 else (-1.0, 1.0)

    def _info(self, rewards) -> Dict:
        return {
            "to_move": self.state.current,
            "rewards": rewards,
            "winner": self.state.winner,
            "end_reason": self.state.end_reason,
            "turn": self.state.turn,
        }

    def render(self, perspective: Optional[int] = None) -> str:
        return render_ascii(self.state, perspective)


class SingleAgentEnv:
    """One agent versus a fixed opponent. The opponent sees absolute observations."""

    def __init__(self, opponent, agent_player: int = 0,
                 rules: Optional[RuleConfig] = None, canonical: bool = False):
        self.env = QuoridorEnv(rules, canonical=canonical)
        self.opponent = opponent
        self.agent_player = agent_player

    @property
    def state(self) -> GameState:
        return self.env.state

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None):
        self.env.reset(seed)
        if seed is not None and hasattr(self.opponent, "seed"):
            self.opponent.seed(seed)
        self.opponent.reset(1 - self.agent_player)
        self._play_opponent()
        return self.env.observe(self.agent_player), self._info()

    def step(self, action: int):
        if self.state.current != self.agent_player:
            raise RuntimeError("not the agent's turn")
        self.env.step(action)
        self._play_opponent()
        s = self.state
        reward = 0.0
        if s.is_over and s.winner is not None:
            reward = 1.0 if s.winner == self.agent_player else -1.0
        terminated = s.is_over and s.end_reason != "max_turns"
        truncated = s.is_over and s.end_reason == "max_turns"
        return self.env.observe(self.agent_player), reward, terminated, truncated, self._info()

    def _play_opponent(self) -> None:
        s = self.state
        while s.phase != OVER and s.current != self.agent_player:
            s.step(self.opponent.act(s.observation(s.current)))

    def _info(self) -> Dict:
        s = self.state
        return {"winner": s.winner, "end_reason": s.end_reason, "turn": s.turn}

    def render(self) -> str:
        return render_ascii(self.state, self.agent_player)
