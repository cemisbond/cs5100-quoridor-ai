"""
Quoridor rules engine: 9x9 game board, two players starting in opposite edges.
 Expanded Rule Implemention: Fog of war that prevents the player from seeing the full board. Turns the game from deterministic to stochastic.

Coordinates
    Cells are (x, y). x is the column 0..8 (left to right, letters a..i) and
    y is the row 0..8 (bottom to top, numbers 1..9). Cell index = y * 9 + x.
    Player 0 starts on row 0 and must reach row 8. Player 1 starts on row 8
    and must reach row 0. Player 0 always moves first.

Walls
    A wall is identified by its centre point (cx, cy), each 0..7, plus an
    orientation H or V. The centre is the corner shared by the four cells
    (cx, cy), (cx+1, cy), (cx, cy+1) and (cx+1, cy+1).
        H wall blocks (cx, cy) <-> (cx, cy+1) and (cx+1, cy) <-> (cx+1, cy+1)
        V wall blocks (cx, cy) <-> (cx+1, cy) and (cx, cy+1) <-> (cx+1, cy+1)

Action encoding (NUM_ACTIONS = 209), designed for masked policies
      0 ..  80   pawn to cell (y * 9 + x); also used to pick a start cell in setup
     81 .. 144   horizontal wall at centre (cy * 8 + cx)
    145 .. 208   vertical wall at centre   (cy * 8 + cx)
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Default Values
# ---------------------------------------------------------------------------

N = 9                       # board width / height
WN = N - 1                  # wall-centre grid width / height
NUM_CELLS = N * N           # 81
NUM_WALL_SLOTS = WN * WN    # 64
H, V = 0, 1
H_WALL_OFFSET = NUM_CELLS
V_WALL_OFFSET = NUM_CELLS + NUM_WALL_SLOTS
NUM_ACTIONS = NUM_CELLS + 2 * NUM_WALL_SLOTS   # 209
UNREACHABLE = 999

SETUP = "setup"
PLAY = "play"
OVER = "over"

DIRECTIONS = ((0, 1), (0, -1), (1, 0), (-1, 0))

Cell = Tuple[int, int]
Wall = Tuple[int, int, int]   # (orientation, cx, cy)


class IllegalActionError(ValueError):
    """Raised when an action is not legal in the current state."""


# ---------------------------------------------------------------------------
# Rule Configuration - Default Rule Set
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RuleConfig:
    """
    The rules indicated below are based on the standard Quoridor rules and includes the additional Fog of War (FOW) implementation and an additional optional rule for potential draws.

    """

    walls_per_player: int = 10          # The number of walls available per player - Default: 10
    choose_start: bool = False          # Players can pick the starting cell on their home row - Default: False
    default_start_col: Optional[int] = None  # Manual default starting column - None - center of home row (9 x 9) -  N // 2 (4 for 9, 5 for 10, 5 for 11) - If choose_start is True, agent can pick start
    fog_of_war: bool = False             # Extended Implementation - Fog of War (FOW) - Default: False
    home_visibility: int = 1             # FOW - initial visibility of agent's 4 home rows
    middle_visibility: int = 0           # FOW - initial visibility of the middle row
    enemy_visibility: int = -1           # FOW - initial visibility of the opponent's 4 rows
    wall_vis_near: int = 2               # FOW -  change on the 4 cells touching a new wall
    wall_vis_far: int = 1                # FOW -  change on the ring around those 4 cells
    wall_affects_opponent: bool = True   # FOW -  the opponent loses what the placer gains
    see_adjacent_to_pawn: bool = True    # FOW - cells next to your pawn are always visible
    max_turns: int = 200                # Plies after start before a draw is reached - Set to 0 for no limit - Default: 200
    last_chance: bool = False             # Optional Rule - If player 1 wins, player 2 gets one last turn, both reaching is a draw - Default: False
                                        
## FOW - Wall Visibility Rule
def wall_visibility_footprint(orientation: int, cx: int, cy: int) -> Tuple[List[Cell], List[Cell]]:
    """Return (near_cells, far_cells) whose visibility a wall changes.

    "near" is the 2x2 block touching the wall's centre
    
    "far" is the ring of 8 cells orthogonally adjacent to that block.
    """
    near = [(cx, cy), (cx + 1, cy), (cx, cy + 1), (cx + 1, cy + 1)]

    far = [
        (cx - 1, cy), (cx - 1, cy + 1), (cx + 2, cy), (cx + 2, cy + 1),
        (cx, cy - 1), (cx + 1, cy - 1), (cx, cy + 2), (cx + 1, cy + 2),
    ]

    inside = lambda c: 0 <= c[0] < N and 0 <= c[1] < N #Check if the cell is inside the board

    return [c for c in near if inside(c)], [c for c in far if inside(c)]

# ---------------------------------------------------------------------------
# Action and geometry helpers
# ---------------------------------------------------------------------------

def home_row(player: int) -> int:
    return 0 if player == 0 else N - 1


def goal_row(player: int) -> int:
    return N - 1 if player == 0 else 0


def cell_index(x: int, y: int) -> int:
    return y * N + x

def move_action(x: int, y: int) -> int:
    return y * N + x


def wall_action(orientation: int, cx: int, cy: int) -> int:
    base = H_WALL_OFFSET if orientation == H else V_WALL_OFFSET
    return base + cy * WN + cx


def is_move_action(a: int) -> bool:
    return 0 <= a < NUM_CELLS


def is_wall_action(a: int) -> bool:
    return NUM_CELLS <= a < NUM_ACTIONS


def action_cell(a: int) -> Cell:
    return (a % N, a // N)


def action_wall(a: int) -> Wall:
    if a < V_WALL_OFFSET:
        o, s = H, a - H_WALL_OFFSET
    else:
        o, s = V, a - V_WALL_OFFSET
    return (o, s % WN, s // WN)


def flip_cell(c: Cell) -> Cell:
    """Mirror a cell top-to-bottom (used for player-relative views)."""
    return (c[0], N - 1 - c[1])


def flip_action(a: int) -> int:
    """Mirror an action top-to-bottom. flip_action(flip_action(a)) == a."""
    if is_move_action(a):
        x, y = action_cell(a)
        return move_action(x, N - 1 - y)
    o, cx, cy = action_wall(a)
    return wall_action(o, cx, WN - 1 - cy)


def wall_edges(orientation: int, cx: int, cy: int) -> Tuple[int, int]:
    """Edge ids blocked by a wall. Up-edge of cell i is i; right-edge is 81 + i."""
    if orientation == H:
        return (cy * N + cx, cy * N + cx + 1)
    return (NUM_CELLS + cy * N + cx, NUM_CELLS + (cy + 1) * N + cx)


def walls_cutting_edge(edge: int) -> List[Wall]:
    """All wall placements that would block a given edge."""
    if edge < NUM_CELLS:
        x, y = edge % N, edge // N
        return [(H, cx, y) for cx in (x - 1, x) if 0 <= cx < WN]
    i = edge - NUM_CELLS
    x, y = i % N, i // N
    return [(V, x, cy) for cy in (y - 1, y) if 0 <= cy < WN]


def path_edges(path: Sequence[Cell]) -> Set[int]:
    """Edge ids used by a path of orthogonally adjacent cells."""
    edges: Set[int] = set()
    for (ax, ay), (bx, by) in zip(path, path[1:]):
        if by == ay + 1:
            edges.add(ay * N + ax)
        elif by == ay - 1:
            edges.add(by * N + bx)
        elif bx == ax + 1:
            edges.add(NUM_CELLS + ay * N + ax)
        else:
            edges.add(NUM_CELLS + by * N + bx)
    return edges


# ---------------------------------------------------------------------------
# Game state
# ---------------------------------------------------------------------------

class GameState:
    """Complete (omniscient) game state. Agents should use observation()."""

    __slots__ = (
        "rules", "pos", "walls_left", "wall_slots", "block_up", "block_right",
        "vis", "current", "phase", "turn", "winner", "end_reason",
        "pending_winner", "history",
    )

    def __init__(self, rules: Optional[RuleConfig] = None):
        self.rules = rules or RuleConfig()
        self.pos: List[Optional[Cell]] = [None, None]
        self.walls_left = [self.rules.walls_per_player] * 2
        self.wall_slots = bytearray(NUM_WALL_SLOTS)   # 0 empty, 1 H, 2 V
        self.block_up = bytearray(NUM_CELLS)          # (x,y) <-> (x,y+1) blocked
        self.block_right = bytearray(NUM_CELLS)       # (x,y) <-> (x+1,y) blocked
        self.vis = [self._initial_visibility(0), self._initial_visibility(1)]
        self.current = 0
        self.turn = 0
        self.winner: Optional[int] = None
        self.end_reason: Optional[str] = None
        self.pending_winner: Optional[int] = None
        self.history: List[int] = []
        if self.rules.choose_start:
            self.phase = SETUP
        else:
            c = self.rules.default_start_col
            if c is None:
                c = N // 2
            self.pos = [(c, home_row(0)), (c, home_row(1))]
            self.phase = PLAY

    # -- basics -------------------------------------------------------------

    @property
    def is_over(self) -> bool:
        return self.phase == OVER

    def copy(self) -> "GameState":
        s = GameState.__new__(GameState)
        s.rules = self.rules
        s.pos = list(self.pos)
        s.walls_left = list(self.walls_left)
        s.wall_slots = bytearray(self.wall_slots)
        s.block_up = bytearray(self.block_up)
        s.block_right = bytearray(self.block_right)
        s.vis = [list(self.vis[0]), list(self.vis[1])]
        s.current = self.current
        s.phase = self.phase
        s.turn = self.turn
        s.winner = self.winner
        s.end_reason = self.end_reason
        s.pending_winner = self.pending_winner
        s.history = list(self.history)
        return s

    # -- geometry -----------------------------------------------------------

    def can_step(self, x: int, y: int, dx: int, dy: int) -> bool:
        """True if a pawn could step from (x, y) by (dx, dy) ignoring pawns."""
        if dy == 1:
            return y < N - 1 and not self.block_up[y * N + x]
        if dy == -1:
            return y > 0 and not self.block_up[(y - 1) * N + x]
        if dx == 1:
            return x < N - 1 and not self.block_right[y * N + x]
        return x > 0 and not self.block_right[y * N + x - 1]

    def _slot_free(self, o: int, cx: int, cy: int) -> bool:
        s = cy * WN + cx
        slots = self.wall_slots
        if slots[s]:
            return False                      # same centre: overlap or cross
        if o == H:
            if cx > 0 and slots[s - 1] == 1:
                return False
            if cx < WN - 1 and slots[s + 1] == 1:
                return False
        else:
            if cy > 0 and slots[s - WN] == 2:
                return False
            if cy < WN - 1 and slots[s + WN] == 2:
                return False
        return True

    def _set_blocks(self, o: int, cx: int, cy: int, value: int) -> None:
        if o == H:
            self.block_up[cy * N + cx] = value
            self.block_up[cy * N + cx + 1] = value
        else:
            self.block_right[cy * N + cx] = value
            self.block_right[(cy + 1) * N + cx] = value

    # -- paths --------------------------------------------------------------

    def shortest_path(self, player: int, start: Optional[Cell] = None) -> Optional[List[Cell]]:
        """BFS shortest path (ignoring pawns) from start to the player's goal row."""
        start = start if start is not None else self.pos[player]
        if start is None:
            return None
        goal = goal_row(player)
        if start[1] == goal:
            return [start]
        parent = [-2] * NUM_CELLS
        si = start[1] * N + start[0]
        parent[si] = -1
        dq = deque([si])
        while dq:
            ci = dq.popleft()
            x, y = ci % N, ci // N
            for dx, dy in DIRECTIONS:
                if not self.can_step(x, y, dx, dy):
                    continue
                ni = (y + dy) * N + x + dx
                if parent[ni] != -2:
                    continue
                parent[ni] = ci
                if y + dy == goal:
                    path = []
                    while ni != -1:
                        path.append((ni % N, ni // N))
                        ni = parent[ni]
                    return path[::-1]
                dq.append(ni)
        return None

    def has_path(self, player: int) -> bool:
        return self.shortest_path(player) is not None

    def path_length(self, player: int) -> int:
        path = self.shortest_path(player)
        return UNREACHABLE if path is None else len(path) - 1

    def distance_field(self, player: int) -> List[int]:
        """Distance from every cell to the player's goal row (UNREACHABLE if cut off)."""
        dist = [UNREACHABLE] * NUM_CELLS
        goal = goal_row(player)
        dq = deque()
        for x in range(N):
            i = goal * N + x
            dist[i] = 0
            dq.append(i)
        while dq:
            ci = dq.popleft()
            x, y = ci % N, ci // N
            for dx, dy in DIRECTIONS:
                if self.can_step(x, y, dx, dy):
                    ni = (y + dy) * N + x + dx
                    if dist[ni] == UNREACHABLE:
                        dist[ni] = dist[ci] + 1
                        dq.append(ni)
        return dist

    def _paths_edges(self) -> List[Optional[Set[int]]]:
        out: List[Optional[Set[int]]] = []
        for p in (0, 1):
            path = self.shortest_path(p)
            out.append(path_edges(path) if path is not None else None)
        return out

    def _wall_keeps_paths(self, o: int, cx: int, cy: int, paths: List[Optional[Set[int]]]) -> bool:
        e1, e2 = wall_edges(o, cx, cy)
        # A wall that misses both current shortest paths cannot disconnect anyone.
        if all(ps is not None and e1 not in ps and e2 not in ps for ps in paths):
            return True
        self._set_blocks(o, cx, cy, 1)
        try:
            return self.has_path(0) and self.has_path(1)
        finally:
            self._set_blocks(o, cx, cy, 0)

    # -- legality -----------------------------------------------------------

    def pawn_moves(self, player: Optional[int] = None) -> List[Cell]:
        """Destination cells for a pawn move, including straight and diagonal jumps."""
        p = self.current if player is None else player
        x, y = self.pos[p]
        opp = self.pos[1 - p]
        out: List[Cell] = []
        for dx, dy in DIRECTIONS:
            if not self.can_step(x, y, dx, dy):
                continue
            nx, ny = x + dx, y + dy
            if opp != (nx, ny):
                out.append((nx, ny))
            elif self.can_step(nx, ny, dx, dy):
                out.append((nx + dx, ny + dy))                 # straight jump
            else:
                for pdx, pdy in ((dy, dx), (-dy, -dx)):        # diagonal jumps
                    if self.can_step(nx, ny, pdx, pdy):
                        out.append((nx + pdx, ny + pdy))
        return out

    def wall_is_legal(self, o: int, cx: int, cy: int, player: Optional[int] = None) -> bool:
        p = self.current if player is None else player
        if self.phase != PLAY or self.walls_left[p] <= 0:
            return False
        if not (0 <= cx < WN and 0 <= cy < WN) or not self._slot_free(o, cx, cy):
            return False
        return self._wall_keeps_paths(o, cx, cy, self._paths_edges())

    def is_legal(self, a: int) -> bool:
        if self.phase == OVER or not (0 <= a < NUM_ACTIONS):
            return False
        p = self.current
        if is_move_action(a):
            x, y = action_cell(a)
            if self.phase == SETUP:
                return y == home_row(p)
            return (x, y) in self.pawn_moves(p)
        if self.phase != PLAY:
            return False
        o, cx, cy = action_wall(a)
        return self.wall_is_legal(o, cx, cy, p)

    def legal_actions(self) -> List[int]:
        if self.phase == OVER:
            return []
        p = self.current
        if self.phase == SETUP:
            return [move_action(x, home_row(p)) for x in range(N)]
        acts = sorted(move_action(x, y) for x, y in self.pawn_moves(p))
        if self.walls_left[p] > 0:
            paths = self._paths_edges()
            for o, base in ((H, H_WALL_OFFSET), (V, V_WALL_OFFSET)):
                for cy in range(WN):
                    for cx in range(WN):
                        if self._slot_free(o, cx, cy) and self._wall_keeps_paths(o, cx, cy, paths):
                            acts.append(base + cy * WN + cx)
        return acts

    def action_mask(self) -> List[bool]:
        mask = [False] * NUM_ACTIONS
        for a in self.legal_actions():
            mask[a] = True
        return mask

    # -- transitions --------------------------------------------------------

    def step(self, a: int, validate: bool = True) -> None:
        """Apply an action for the player to move. Raises IllegalActionError."""
        if self.phase == OVER:
            raise IllegalActionError("the game is over")
        if validate and not self.is_legal(a):
            from .notation import action_to_str
            label = action_to_str(a) if 0 <= a < NUM_ACTIONS else "out of range"
            raise IllegalActionError(f"illegal action {a} ({label}) for player {self.current}")
        p = self.current
        self.history.append(a)

        if is_move_action(a):
            self.pos[p] = action_cell(a)
            if self.phase == SETUP:
                if self.pos[1 - p] is None:
                    self.current = 1 - p
                else:
                    self.phase = PLAY
                    self.current = 0
                return
        else:
            o, cx, cy = action_wall(a)
            self.wall_slots[cy * WN + cx] = 1 + o
            self._set_blocks(o, cx, cy, 1)
            self.walls_left[p] -= 1
            self._apply_wall_visibility(p, o, cx, cy)

        self.turn += 1
        self._resolve_end(p)
        if self.phase != OVER:
            self.current = 1 - p

    def _resolve_end(self, p: int) -> None:
        reached = self.pos[p][1] == goal_row(p)
        if self.pending_winner is not None:
            # Player 1's last-chance reply after player 0 reached the goal.
            if reached:
                self._finish(None, "both_reached")
            else:
                self._finish(self.pending_winner, "goal")
        elif reached:
            if p == 0 and self.rules.last_chance:
                self.pending_winner = 0
            else:
                self._finish(p, "goal")
        elif self.rules.max_turns and self.turn >= self.rules.max_turns:
            self._finish(None, "max_turns")

    def _finish(self, winner: Optional[int], reason: str) -> None:
        self.phase = OVER
        self.winner = winner
        self.end_reason = reason

    # -- fog of war ---------------------------------------------------------

    def _initial_visibility(self, p: int) -> List[int]:
        r = self.rules
        vis = [0] * NUM_CELLS
        mid = N // 2
        for y in range(N):
            if y == mid:
                v = r.middle_visibility
            elif (y < mid) == (p == 0):
                v = r.home_visibility
            else:
                v = r.enemy_visibility
            for x in range(N):
                vis[y * N + x] = v
        return vis

    def _apply_wall_visibility(self, p: int, o: int, cx: int, cy: int) -> None:
        r = self.rules
        near, far = wall_visibility_footprint(o, cx, cy)
        for cells, amount in ((near, r.wall_vis_near), (far, r.wall_vis_far)):
            for x, y in cells:
                i = y * N + x
                self.vis[p][i] += amount
                if r.wall_affects_opponent:
                    self.vis[1 - p][i] -= amount

    def is_visible(self, player: int, cell: Cell) -> bool:
        if not self.rules.fog_of_war:
            return True
        x, y = cell
        me = self.pos[player]
        if me is not None:
            if me == cell:
                return True
            if self.rules.see_adjacent_to_pawn and abs(me[0] - x) + abs(me[1] - y) == 1:
                return True
        return self.vis[player][y * N + x] >= 0

    def visible_mask(self, player: int) -> List[bool]:
        return [self.is_visible(player, (i % N, i // N)) for i in range(NUM_CELLS)]

    def observation(self, player: Optional[int] = None) -> Dict:
        """What one player is allowed to see. All coordinates are absolute.

        board[y][x]: -1 hidden by fog, 0 empty, 1 own pawn, 2 opponent pawn.
        h_walls / v_walls[cy][cx]: 1 if a wall occupies that centre (walls are
        never hidden). action_mask is all False unless it is this player's turn.
        """
        p = self.current if player is None else player
        mask = self.visible_mask(p)
        board = [[0 if mask[y * N + x] else -1 for x in range(N)] for y in range(N)]
        me, opp = self.pos[p], self.pos[1 - p]
        if me is not None:
            board[me[1]][me[0]] = 1
        opp_visible = opp is not None and mask[opp[1] * N + opp[0]]
        if opp_visible:
            board[opp[1]][opp[0]] = 2
        slots = self.wall_slots
        return {
            "player": p,
            "to_move": self.current,
            "phase": self.phase,
            "turn": self.turn,
            "board": board,
            "position": me,
            "opponent_position": opp if opp_visible else None,
            "walls_left": self.walls_left[p],
            "opponent_walls_left": self.walls_left[1 - p],
            "h_walls": [[1 if slots[cy * WN + cx] == 1 else 0 for cx in range(WN)] for cy in range(WN)],
            "v_walls": [[1 if slots[cy * WN + cx] == 2 else 0 for cx in range(WN)] for cy in range(WN)],
            "action_mask": self.action_mask() if (p == self.current and not self.is_over)
            else [False] * NUM_ACTIONS,
            "winner": self.winner,
        }

    # -- serialization ------------------------------------------------------

    def walls(self) -> List[Wall]:
        out = []
        for s, k in enumerate(self.wall_slots):
            if k:
                out.append((k - 1, s % WN, s // WN))
        return out

    def snapshot(self) -> Dict:
        """Full state as plain data, handy for parity tests against the JS engine."""
        return {
            "phase": self.phase, "current": self.current, "turn": self.turn,
            "positions": list(self.pos), "walls_left": list(self.walls_left),
            "walls": self.walls(), "winner": self.winner, "end_reason": self.end_reason,
            "pending_winner": self.pending_winner,
            "visibility": [list(self.vis[0]), list(self.vis[1])],
        }

    def to_dict(self) -> Dict:
        """Rules plus action history. Only valid for games played from the start."""
        return {"rules": asdict(self.rules), "history": list(self.history)}

    @classmethod
    def replay(cls, actions: Sequence[int], rules: Optional[RuleConfig] = None) -> "GameState":
        s = cls(rules)
        for a in actions:
            s.step(a)
        return s

    @classmethod
    def from_dict(cls, d: Dict) -> "GameState":
        return cls.replay(d["history"], RuleConfig(**d["rules"]))

    @classmethod
    def from_position(
        cls,
        positions: Sequence[Cell],
        walls: Sequence[Tuple[int, ...]] = (),
        walls_left: Optional[Sequence[int]] = None,
        current: int = 0,
        turn: int = 0,
        rules: Optional[RuleConfig] = None,
    ) -> "GameState":
        """Build an arbitrary mid-game position (for tests, puzzles, search).

        walls: (orientation, cx, cy) or (orientation, cx, cy, owner). When an
        owner is given, that wall's fog-of-war effect is applied too.
        """
        s = cls(rules)
        s.phase = PLAY
        s.pos = [tuple(positions[0]), tuple(positions[1])]
        for w in walls:
            o, cx, cy = w[0], w[1], w[2]
            if not s._slot_free(o, cx, cy):
                raise ValueError(f"wall {w} overlaps another wall")
            s.wall_slots[cy * WN + cx] = 1 + o
            s._set_blocks(o, cx, cy, 1)
            if len(w) > 3 and w[3] is not None:
                s._apply_wall_visibility(w[3], o, cx, cy)
        if walls_left is not None:
            s.walls_left = list(walls_left)
        s.current = current
        s.turn = turn
        return s
