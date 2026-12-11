import math
import random
import time
from typing import Dict, List, Optional, Set, Tuple

from .base_agents import BeliefAgent, _candidate_walls, legal_from_mask
from .engine import SETUP, UNREACHABLE, Cell, GameState, RuleConfig, move_action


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


class MCTSAgent(BeliefAgent):
    name = "mcts"

    def __init__(
        self,
        iterations: int = 1500,              # Simulation count per move
        time_limit: Optional[float] = None,  # Optional per-move time cap (seconds)
        exploration: float = 0.3,           # UCB exploration constant
        rollout_depth: int = 0,              # 0 = direct heuristic leaf eval; >0 = truncated rollout plies
        rollout_epsilon: float = 0.15,       # Random move/wall rate when rollout_depth > 0
        rules: Optional[RuleConfig] = None,  # Manual Rule Set
        seed: Optional[int] = None,          # Manual RNG Seed Set
        determinize_fog: bool = True,        # Toggle per-iteration opponent sampling under Fog of War
        #WALL
        wall_weight: float = 0.25,           # Wall count weight in heuristic evaluation
        wall_curve: float = 1.0,             # 1.0 = linear; 0.5 = sqrt conservation
        sigmoid_slope: float = -0.35,        # steepness of leaf value sigmoid
        max_walls: Optional[int] = 10,     # optional top-K root wall cap by path gain
    ) -> None:
        super().__init__(rules)

        # Hyperparameter Values
        self.iterations = iterations
        self.time_limit = time_limit
        self.exploration = exploration
        self.rollout_depth = rollout_depth
        self.rollout_epsilon = rollout_epsilon
        self.determinize_fog = determinize_fog
        #WALL
        self.wall_weight = wall_weight
        self.wall_curve = wall_curve
        self.sigmoid_slope = sigmoid_slope
        self.max_walls = max_walls
        # RNG
        self.rng = random.Random(seed)
        self.nodes = 0          # tree nodes created for the last move (for analysis)
        self.root_size = None   # actions considered at the root for the last move

    def seed(self, seed: int) -> None:
        self.rng.seed(seed)

    # Action - Select an Action
    def act(self, obs: Dict) -> int:
        self.nodes, self.root_size = 0, None
        legal = legal_from_mask(obs["action_mask"])
        if len(legal) == 1:
            return legal[0]

        if obs["phase"] == SETUP:
            a = self._setup_action(obs)
            return a if a in legal else self.rng.choice(legal)

        base_state = self._belief_state(obs)
        legal_set = set(legal)
        root_actions = self.pruned_actions(base_state, legal_set, is_root=True)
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
        fog_prior = self.fog_prior(obs) if use_fog_sampling else None
        deadline = (
            (time.perf_counter() + self.time_limit)
            if self.time_limit is not None
            else None
        )

        # Iterations
        iterations = 0
        while not self.budget_check(iterations, deadline):
            node = root
            state = (
                self.belief_state_sample(base_state, fog_prior)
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
            return legal[0]

        max_child = max(root.children, key=lambda c: c.visits)
        return max_child.action

    def budget_check(self, it: int, deadline: Optional[float]) -> bool:
        if deadline is not None:
            return it > 0 and time.perf_counter() >= deadline
        return it >= self.iterations

    def fog_prior(self, obs: Dict) -> Tuple[List[Cell], List[float]]:
        """Cells the hidden opponent could be on, weighted toward where it was last seen.
        Computed once per move; cells walled off from the opponent's goal are excluded."""
        cells, _ = self._hidden_candidates(obs)
        tx, ty = self._opponent_target()
        weights = [1.0 / (1.0 + abs(x - tx) + abs(y - ty)) for x, y in cells]
        return cells, weights

    def belief_state_sample(self, base_state: GameState, prior: Tuple[List[Cell], List[float]]) -> GameState:
        """Determinization: copy the belief state with the opponent at a sampled hidden cell."""
        state = base_state.copy()
        cells, weights = prior
        if cells:
            state.pos[1 - self.player] = self.rng.choices(cells, weights=weights, k=1)[0]
        return state

    def pruned_actions(self, state: GameState, legal_set: Optional[Set[int]] = None, is_root: bool = False) -> List[int]:
        p = state.current
        opp_pos = state.pos[1 - p]
        moves = [
            move_action(x, y)
            for x, y in state.pawn_moves(p)
            if (x, y) != opp_pos
        ]
        walls = _candidate_walls(state, p)

        dist = state.distance_field(p)
        moves.sort(key=lambda a: dist[a], reverse=True)

        if is_root and self.max_walls is not None and walls:
            d_me = state.path_length(p)
            d_opp = state.path_length(1 - p)
            scored = []
            for w in walls:
                s2 = state.copy()
                s2.step(w, validate=False)
                gain = (s2.path_length(1 - p) - d_opp) - (s2.path_length(p) - d_me)
                scored.append((gain, w))
            # Prefer strictly positive-gain walls; fall back to all if none exist
            positive = [item for item in scored if item[0] > 0]
            pool = positive if positive else scored
            # Ascending sort: the highest-gain wall is the last wall in the list, so it
            # is the first wall expanded (pawn moves come after the walls and are popped first)
            pool.sort(key=lambda item: item[0])
            walls = [w for _, w in pool[-self.max_walls :]]
        else:
            self.rng.shuffle(walls)

        actions = walls + moves
        if legal_set is not None:
            actions = [a for a in actions if a in legal_set]
        return actions

    # -----------------------------------------------------------------------
    # MCTS Iteration Phases
    # -----------------------------------------------------------------------

    # The tree is shared by every determinization (sampled opponent position) under
    # fog, so an action stored in the tree may be illegal in the current sample.
    # With validate_moves, selection and expansion skip such actions for this
    # iteration only: they stay in the tree and are used by samples where they are legal.

    def ucb_select(self, children: List[MCTSNode], parent_visits: int) -> MCTSNode:
        """UCB1: argmax  child.wins / child.visits + c * sqrt(ln(parent_visits) / child.visits)"""
        log_n = math.log(parent_visits)
        c = self.exploration
        return max(children, key=lambda ch: ch.wins / ch.visits + c * math.sqrt(log_n / ch.visits))

    def next_untried(self, node: MCTSNode, state: GameState, validate_moves: bool) -> int:
        """Index in node.untried_actions of the next action to expand, or -1 if none.
        Actions are expanded from the end of the list (best-ordered moves first)."""
        untried = node.untried_actions
        if not validate_moves:
            return len(untried) - 1
        for i in range(len(untried) - 1, -1, -1):
            if state.is_legal(untried[i]):
                return i
        return -1

    # PHASE 1 - SELECTION
    def selection(
        self, node: MCTSNode, state: GameState, validate_moves: bool
    ) -> MCTSNode:
        while not state.is_over and self.next_untried(node, state, validate_moves) < 0:
            if validate_moves:
                children = [c for c in node.children if state.is_legal(c.action)]
                parent_visits = sum(c.visits for c in children)   # visits this sample could have made
            else:
                children = node.children
                parent_visits = node.visits
            if not children:
                break
            node = self.ucb_select(children, parent_visits)
            state.step(node.action, validate=False)
        return node

    # PHASE 2 - EXPANSION
    def expansion(
        self, node: MCTSNode, state: GameState, validate_moves: bool
    ) -> MCTSNode:
        if state.is_over:
            return node
        i = self.next_untried(node, state, validate_moves)
        if i < 0:
            return node
        action = node.untried_actions.pop(i)

        mover = state.current
        state.step(action, validate=False)
        next_actions = [] if state.is_over else self.pruned_actions(state)
        child = MCTSNode(
            action=action,
            parent=node,
            player=mover,
            untried_actions=next_actions,
        )
        node.children.append(child)
        self.nodes += 1
        return child

    # PHASE 3 - ROLLOUT
    def rollout(self, state: GameState) -> None:
        for _ in range(self.rollout_depth):
            if state.is_over:
                break

            p = state.current
            moves = [move_action(x, y) for x, y in state.pawn_moves(p)]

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
                state.step(self.rng.choice(pool), validate=False)

    # PHASE 3 - ROLLOUT EVALUATION
    def rollout_evaluation(self, state: GameState) -> float:
        if state.is_over:
            if state.winner == 0:
                return 1.0
            if state.winner == 1:
                return 0.0
            return 0.5

        d0 = state.path_length(0)
        d1 = state.path_length(1)
        if d0 >= UNREACHABLE:
            return 0.0
        if d1 >= UNREACHABLE:
            return 1.0

        #WALL CALCULATION
        path_advantage = d1 - d0
        w0 = state.walls_left[0] ** self.wall_curve
        w1 = state.walls_left[1] ** self.wall_curve
        wall_advantage = self.wall_weight * (w0 - w1)
        tempo = 0.5 if state.current == 0 else -0.5
        diff = path_advantage + wall_advantage + tempo

        return 1.0 / (1.0 + math.exp(self.sigmoid_slope * diff))

    # PHASE 4 - BACKUP
    def backup(self, node: Optional[MCTSNode], reward_p0: float) -> None:
        while node is not None:
            node.visits += 1
            if node.player == 0:
                node.wins += reward_p0
            else:
                node.wins += 1.0 - reward_p0
            node = node.parent