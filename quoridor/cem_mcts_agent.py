import math
import time
import random
from typing import Dict, List, Optional, Set

from .engine import (
    N, NUM_CELLS, SETUP, UNREACHABLE, WN, Cell, GameState, RuleConfig,
    action_cell, home_row, is_move_action, path_edges, wall_action, walls_cutting_edge, move_action,
)
from .base_agents import BeliefAgent, _candidate_walls, legal_from_mask


class MCTSNode:
     
    # Memory optimization: fixed attribute layout (no per-instance __dict__)
    __slots__ = (
        "parent",
        "action",
        "player",
        "children",
        "untried_actions",
        "wins",
        "visits",
    )
    def __init__(
        self,
        action: Optional[int] = None,
        parent: Optional["MCTSNode"] = None,
        player: int = 1,
        untried_actions: Optional[List[int]] = None,
    ) -> None:
        self.parent = parent
        self.action = action  
        self.player = player  # Player ID (0 or 1) who executed `action`
        self.children: List["MCTSNode"] = []
        self.untried_actions: List[int] = (
            untried_actions if untried_actions is not None else []
        )
        # Node Value Counters:
        self.wins: float = 0.0
        self.visits: int = 0

    def ucb_tree(self, exploration: float) -> "MCTSNode":
        """
            UCB Rule applied as such:
            argmax (child.wins / child.visits) + exploration * sqrt(ln(parent.visits) / child.visits)
        """
        log_parent_visits = math.log(self.visits)
        return max(
            self.children,
            key=lambda child: (child.wins / child.visits)
            + exploration * math.sqrt(log_parent_visits / child.visits),
        )

class MCTSAgent(BeliefAgent):
    
    def __init__(
        self,
        iterations: int = 512,               # Simulation Count per move - initial test value 100
        time_limit: Optional[float] = None,  # Time Limit - Initially turned off, potential use for improvement
        exploration: float = 0.5, #math.sqrt(1.8),   # Exploration Constant - Initially sqrt of 2, similar to PS4
        rollout_depth: int = 16,             # Max plies simulated per rollout before cutoff
        rollout_epsilon: float = 0.05,        # 20% chance of random move/wall vs 80% shortest-path step
        rules: Optional[RuleConfig] = None,  # Manual Rule Set
        seed: Optional[int] = None,          # Manual RNG Seed Set
        determinize_fog: bool = True,        # Toggle per-iteration opponent sampling under Fog of War
    ) -> None:
        super().__init__(rules)

        # Hyperparameter Values
        self.iterations = iterations
        self.time_limit = time_limit
        self.exploration = exploration
        self.rollout_depth = rollout_depth
        self.rollout_epsilon = rollout_epsilon
        self.determinize_fog = determinize_fog
        # RNG
        self.rng = random.Random(seed)
        self.nodes = 0          # tree nodes created for the last move (for the analysis)
        self.root_size = None   # actions considered at the root for the last move
    
    def seed(self, seed: int) -> None:
        self.rng.seed(seed)

    #Action - Select an Action
    def act(self, obs: Dict) -> int:
        self.nodes, self.root_size = 0, None
        legal = legal_from_mask(obs["action_mask"])
        if len(legal) == 1:
            return legal[0]

        if obs["phase"] == SETUP:
            a = self._setup_action(obs)
            # RNG if no other action
            return a if a in legal else self.rng.choice(legal)

        base_state = self._belief_state(obs)
        legal_set = set(legal)
        root_actions = self.pruned_actions(base_state, legal_set)
        self.root_size = len(root_actions)

        if not root_actions:
            return legal[0]
        if len(root_actions) == 1:
            return root_actions[0]

        root = MCTSNode(
            player=1 - self.player,
            untried_actions=root_actions,
        )

        use_fog_sampling = self.determinize_fog and obs["opponent_position"] is None
        deadline = (
            (time.perf_counter() + self.time_limit)
            if self.time_limit is not None
            else None
        )

        deadline = (
            (time.perf_counter() + self.time_limit)
            if self.time_limit is not None
            else None
        )
        #Iterations
        iterations = 0
        while not self.budget_check(iterations, deadline):
            node = root
            state = (
                self.belief_state_sample(obs, base_state)
                if use_fog_sampling
                else base_state.copy()
            )

            # 1. Selection
            node = self.selection(node, state, validate_moves=use_fog_sampling)

            # 2. Expansion
            node = self.expansion(node, state, validate_moves=use_fog_sampling)

            # 3. Rollout
            self.rollout(state)

            # 4. Rollout Evaluation
            reward_p0 = self.rollout_evaluation(state)

            # 5. Backup
            self.backup(node, reward_p0)

            iterations += 1

        if not root.children:
            return root_actions[0]

        max_child = max(root.children, key=lambda c: c.visits)
        return max_child.action
    
    def budget_check(self, it: int, deadline: Optional[float]) -> bool:
        if deadline is not None:
            return it > 0 and time.perf_counter() >= deadline
        return it >= self.iterations
    
    def belief_state_sample(self, obs: Dict, base_state: GameState) -> GameState:
        state = base_state.copy()
        board = obs["board"]

        hidden = [
            (x, y)
            for y in range(N)
            for x in range(N)
            if board[y][x] == -1
        ]
        if not hidden:
            return state

        opp = 1 - self.player
        target = self.last_seen or (N // 2, home_row(opp))

        weights = [
            1.0 / (1.0 + abs(x - target[0]) + abs(y - target[1]))
            for x, y in hidden
        ]

        # RNG
        state.pos[opp] = self.rng.choices(hidden, weights=weights, k=1)[0]
        return state

    def pruned_actions(
        self, state: GameState, legal_set: Optional[Set[int]] = None
    ) -> List[int]:
        """Return legal pawn moves plus walls that directly cut the opponent's shortest path."""
        p = state.current
        opp_pos = state.pos[1 - p]
        moves = [
            move_action(x, y)
            for x, y in state.pawn_moves(p)
            if (x, y) != opp_pos
        ]
        walls = _candidate_walls(state, p)
        actions = moves + walls
        if legal_set is not None:
            actions = [a for a in actions if a in legal_set]

        # RNG: Shuffle candidate actions in-place so `expansion` pops them in random order
        self.rng.shuffle(actions)
        return actions
    
    ##MCTS ITERATION PHASES

    # PHASE 1 - SELECTION
    def selection(
        self, node: MCTSNode, state: GameState, validate_moves: bool
    ) -> MCTSNode:
        while not node.untried_actions and node.children and not state.is_over:
            if validate_moves:
                valid_children = [
                    c for c in node.children if state.is_legal(c.action)
                ]
                if not valid_children:
                    break
                log_visits = math.log(sum(c.visits for c in valid_children))
                node = max(
                    valid_children,
                    key=lambda c: (c.wins / c.visits)
                    + self.exploration * math.sqrt(log_visits / c.visits),
                )
            else:
                node = node.ucb_tree(self.exploration)
            state.step(node.action, validate=False)
        return node

    # PHASE 2 - EXPANSION
    def expansion(
        self, node: MCTSNode, state: GameState, validate_moves: bool
    ) -> MCTSNode:
        while node.untried_actions and not state.is_over:
            action = node.untried_actions.pop()

            if validate_moves and not state.is_legal(action):
                continue

            mover = state.current
            state.step(action, validate=False)
            next_actions = (
                [] if state.is_over else self.pruned_actions(state)
            )
            child = MCTSNode(
                action=action,
                parent=node,
                player=mover,
                untried_actions=next_actions,
            )
            node.children.append(child)
            self.nodes += 1
            return child
        return node
    
    #PHASE 3 - ROLLOUT
    def rollout(self, state: GameState) -> None:

        for _ in range(self.rollout_depth):
            if state.is_over:
                break

            p = state.current
            moves = [move_action(x, y) for x, y in state.pawn_moves(p)]

            # RNG
            if moves and self.rng.random() > self.rollout_epsilon:
                dist = state.distance_field(p)
                best_move = min(moves, key=lambda a: dist[a])
                state.step(best_move, validate=False)
            else:
                walls = (
                    _candidate_walls(state, p) if state.walls_left[p] > 0 else []
                )
                pool = moves + walls
                if not pool:
                    break
                # RNG
                state.step(self.rng.choice(pool), validate=False)

    def rollout_evaluation(self, state: GameState) -> float:
        if state.is_over:
            if state.winner == 0:
                return 1
            if state.winner == 1:
                return 0
            return 0.5

        d0 = state.path_length(0)
        d1 = state.path_length(1)
        if d0 >= UNREACHABLE:
            return 0
        if d1 >= UNREACHABLE:
            return 1

        wall_weight = 0.15
        path_advantage = d1 - d0
        wall_advantage = wall_weight * (state.walls_left[0] - state.walls_left[1])
        diff = path_advantage + wall_advantage

        sigmoid_slope = -0.5
        return 1.0 / (1.0 + math.exp(sigmoid_slope * diff))

    #PHASE 4 - BACKUP
    def backup(self, node: Optional[MCTSNode], reward_p0: float) -> None:
        while node is not None:
            node.visits += 1
            if node.player == 0:
                node.wins += reward_p0
            else:
                node.wins += 1 - reward_p0
            node = node.parent