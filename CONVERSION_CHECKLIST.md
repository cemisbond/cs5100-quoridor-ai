# Quanridor: JavaScript → Python conversion checklist

Source: https://github.com/marcpinet/quanridor (archived June 30, 2025, read-only).

Status key: `[x]` done in the accompanying Python port · `[ ]` still to do.
Most open items are **verification against the JS source**, which could not be read
while building this port (only the README and `package.json` were accessible).

---

## 1. Scope and inventory

- [ ] Clone the repo and list every file under `back/` and `front/` that holds game rules
      (move generation, wall validation, pathfinding, visibility, win detection), separating it
      from UI, networking, and persistence code. `package.json` names `back/index.js` as the
      server entry point; trace from there and from the front-end's local-game page.
- [ ] Locate the bots (the README mentions several difficulty levels) and note each level's
      algorithm, search depth, evaluation function, and time limit.
- [ ] Check whether the front end and back end each carry their own copy of the rules. If they
      differ, pick one as authoritative (usually the server copy, since it referees online games).
- [x] Leave out of scope: HTML/CSS/canvas UI, socket.io multiplayer, MongoDB persistence,
      JWT auth, chat/emotes, friends, ELO leaderboard, Cordova build, Docker/deploy scripts.
- [ ] Licensing: the root listing shows no LICENSE file, and `package.json` carries npm's
      default `"license": "ISC"` field. Treat the code as all-rights-reserved until the authors
      confirm. Private research use is low-risk; ask before publishing the port.
- [ ] Pin the exact commit hash you compare against.

## 2. Write the rules spec down before porting code

Every item below maps to a field in `RuleConfig` or to one named function, so aligning the
port is a matter of changing values, not rewriting logic.

- [x] 9×9 board, two players, player 1 moves first.
- [ ] Walls per player (default 10) → `RuleConfig.walls_per_player`.
- [ ] Start positions: fixed centre, or chosen on the home row? → `choose_start`, `default_start_col`.
- [ ] Coordinate system: which row is "row 1", whether arrays are `[x][y]` or `[y][x]`, whether
      cells are encoded as `"XY"` strings → update `notation.cell_to_xy_string` / `xy_string_to_cell`.
- [ ] Wall anchor convention: which cell or corner identifies a wall and how orientation is encoded.
- [x] Pawn moves, straight jumps, diagonal jumps when a wall or the board edge is behind the
      opponent (standard Quoridor; confirm the JS does the same).
- [x] Wall rules: no overlap, no crossing, both players must keep a path to their goal row.
- [ ] **Fog of war (highest-risk item):**
  - [ ] Initial visibility per row → `home_visibility`, `middle_visibility`, `enemy_visibility`.
  - [ ] Which cells a new wall affects and by how much → `wall_visibility_footprint()`,
        `wall_vis_near`, `wall_vis_far`.
  - [ ] Whether the opponent loses visibility when you place a wall → `wall_affects_opponent`.
  - [ ] Whether cells next to your pawn are always visible → `see_adjacent_to_pawn`.
  - [ ] Whether walls and wall counts are always visible (assumed yes).
  - [ ] Whether the setup choice of start cell is hidden from the opponent (assumed yes).
- [ ] End conditions: immediate win, or a "last chance" reply for the second player with a draw
      if both arrive → `last_chance`. Turn limit and draw rule → `max_turns`.
- [ ] Handling of illegal moves and bot timeouts (forfeit, random move, retry).

## 3. Port the engine

- [x] Rules engine isolated from all I/O (`engine.py` has no rendering, network, or storage code).
- [x] State with a cheap `copy()` for search; deterministic `legal_actions()` ordering.
- [x] BFS pathfinding; wall legality pruned to walls that cut a current shortest path
      (cross-checked against brute force in the tests).
- [x] Per-player visibility tracking and fog-filtered `observation()`.
- [x] Serialization: `to_dict()` / `from_dict()` (replay), `snapshot()` for diffing.
- [ ] While reading the JS, watch for language differences that change behaviour:
  - [ ] Shallow copies (`[...arr]`, `slice()`, `Object.assign`) sharing nested board arrays. The JS
        may depend on a bug where a bot's search mutates the real board.
  - [ ] Default `Array.prototype.sort()` compares as strings (`[10, 9, 1].sort()` → `[1, 10, 9]`).
        Any move ordering built on it must be replicated or knowingly changed.
  - [ ] Loose equality and string coordinates (`"41" == 41` is true; `"4" + 1` is `"41"`).
  - [ ] Out-of-range lookups: JS returns `undefined` quietly, Python raises `IndexError`, and
        **negative indices wrap around silently** in Python. Port every bounds check explicitly.
  - [ ] `%` and `Math.floor` on negative numbers behave differently from Python's `%` and `//`.
  - [ ] `for...in` over arrays yields string keys.
  - [ ] `Math.random()` → seeded `random.Random` for reproducible experiments.
  - [ ] `async`/`await`, `setTimeout`, socket callbacks → plain synchronous calls.

## 4. Port the bots (optional)

- [x] Baseline agents: `RandomAgent`, `GreedyAgent`, `MinimaxAgent` (alpha-beta, depth 2 default).
- [ ] Port each original difficulty level faithfully if you need them as benchmark opponents.
- [ ] Decide how bots treat hidden information: full-state cheating, last-seen belief (what the
      included search bots do), or sampling over possible opponent positions.

## 5. Agent-development interface

- [x] Fixed 209-action encoding with legal-action masks.
- [x] Fog-filtered observation dicts plus an 8×9×9 tensor encoding.
- [x] Player-relative ("canonical") view so one policy can play both seats.
- [x] Two-player self-play env and single-agent env; +1/−1/0 rewards; `terminated` vs `truncated`.
- [ ] Decide whether the action mask may leak hidden information: a wall can be illegal only
      because it would trap the unseen opponent, and the mask reveals that. Either accept it (if the
      JS validates the same way, it is part of the game) or switch to "illegal = penalty" for walls.
- [ ] Optional: Gymnasium / PettingZoo (AEC) adapters with formal spaces; vectorized envs.
- [ ] Optional: reward shaping (for example, change in path-length difference).

## 6. Verify parity with the JavaScript original

- [ ] Write a Node script that plays random games with the JS engine and logs, at every ply,
      the state, the full legal-move list, and both players' visibility grids.
- [ ] Replay those logs in Python (`GameState.replay`, `snapshot()`), converting notation through
      the interop helpers, and diff legal moves, visibility, and outcomes ply by ply.
- [ ] Add hand-written edge cases found in the JS (the port already covers edge jumps, diagonal
      jumps, T-junction walls, path-sealing walls, last-chance draws, and turn limits).
- [ ] Property tests (e.g. `hypothesis`): paths always exist, wall counts conserved, flip symmetry.
- [ ] For each mismatch, decide whether to match the JS (faithful port) or fix it (intended
      rules), and record the decision.

## 7. Performance and tooling

- [x] Pure-Python baseline, about 1,000 plies/s with full legal-action generation every ply.
- [ ] Profile before optimizing; options are incremental masks, bitboards, numba, or a Rust/C++
      core with Python bindings if you need millions of self-play games.
- [x] `pyproject.toml`, CLI (`python -m quanridor`), test suites runnable with or without pytest.
- [ ] CI (GitHub Actions) for tests, type checking (mypy), and linting (ruff).

## 8. Optional extras

- [ ] Replay viewer (pygame or a small web page) for inspecting agent games.
- [ ] Bridge agents into the original web client (for example, a Python socket.io client) to play
      them against humans.
- [ ] Tournament and Elo harness for comparing agents.
