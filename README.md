# Quoridor AI: A Comparative Analysis of Artificial Intelligence Algorithms in the Game of Quoridor

This project has been developed for the final project for the course CS5100: Foundations of Artificial Intelligence at Khoury College of Computing Sciences for the Fall 2026 semester. Developed by Cem Özsümer and Gaurang Karpe.

>The project builds a dependency-free Python port of the rules of Quoridor with fog of war using the library: https://github.com/marcpinet/quanridor

The test files are used to perform a comparative study of artificial intelligence (AI) models used in games by designing two sophisticated models to play the game of Quoridor.
Specifically, the following algorithms are used:
- Baseline algorithm of basic adversarial search using minimax, greedy and random search.
- Monte Carlo Tree Search (MCTS)
- PPO Learning.

The overall comparison is against the basic adversarial search and we will be analyzing win-rate, average game length and game length (plies), wall depletion curves (early aggressive blocking vs. late-game tactical wall conservation).

## Quick start

Python 3.8+. The engine, terminal game, web server and the random / greedy /
minimax / MCTS agents need no dependencies. Optional extras (see `pyproject.toml`):

| Extra | Installs | Needed for |
|---|---|---|
| `rl` | `torch>=1.13`, `numpy` | the `learning` and `learning_la` agents, PPO training |
| `analysis` | `matplotlib` | the PNG figures written by the scripts in `tests/` |
| `dev` | `pytest` + all of the above | running the tests |

```bash
pip install -e ".[rl,analysis]"   # optional; everything also runs from this folder
python -m quoridor                # play against the greedy bot in the terminal
python web/server.py              # play against the Python agents in a browser (see below)
```

### Play in the terminal

```bash
python -m quoridor --bot minimax --seat 2   # you move second, against minimax
python -m quoridor --fog --choose-start     # fog of war + pick your start square
python -m quoridor --fog --reveal           # fog on, but draw the whole board
```

Type a cell (`e2`) to move, a wall (`e3h`, `e3v`) to place one, `moves` to list
legal actions, `help`, or `quit`. Terminal play offers every registered agent:
`random`, `greedy`, `minimax`, `mcts`, and `learning` / `learning_la` (when torch is installed).

### Agent self-play

```bash
python -m quoridor --selfplay mcts greedy --games 20               # MCTS vs greedy
python -m quoridor --selfplay minimax greedy --games 20 --seed 0   # reproducible run
python -m quoridor --selfplay mcts minimax --games 10 --workers 4 --fog
```

Seats alternate every game, and games run in parallel processes (`--workers`,
default: CPU count; `--workers 1` runs them one after another). The summary
prints win counts per agent, draws, average plies and wall-clock time per game.
Each game starts with 2 random pawn moves (`--opening-plies`): greedy, minimax
and the learning agent are deterministic, so without them every game per seat
would be an exact replay.

| Flag | Default | Meaning |
|---|---|---|
| `--bot` | `greedy` | terminal opponent: `random`, `greedy`, `minimax`, `mcts`, `learning`, `learning_la` |
| `--seat` | `1` | your seat in terminal play (1 moves first) |
| `--selfplay A B` | off | play agent A against agent B instead of a human game |
| `--games` | `20` | number of self-play games |
| `--workers` | CPU count | parallel self-play processes |
| `--seed` | none | seed for reproducible self-play |
| `--opening-plies` | `2` | random pawn moves before the agents take over (`0` = standard start) |
| `--fog` | off | enable fog of war (default: classic Quoridor) |
| `--choose-start` | off | players pick their start square on the home row |
| `--reveal` | off | terminal play: draw the board without fog |

## Agents

| Name | Class | Summary |
|---|---|---|
| `random` | `RandomAgent` | uniform over legal moves; places a wall with probability 0.25 |
| `greedy` | `GreedyAgent` | walks its shortest path; when behind in the path race, places the wall with the best swing |
| `minimax` | `MinimaxAgent` | depth-2 alpha-beta ("baseline"); pawn moves + walls that cut the opponent's shortest path |
| `mcts` | `MCTSAgent` | UCB1 tree search, 1500 iterations per move, heuristic leaf evaluation (see below) |
| `learning` | `LearningAgent` | PPO policy network, plays its top move ("rl", pure PPO) |
| `learning_la` | `LearningLookaheadAgent` | the same network + 1-ply lookahead over its top 10 moves |

All agents get only the fog-filtered observation. The search agents build a
search state from it, guessing a hidden opponent's position from where it was
last seen (`BeliefAgent` in `base_agents.py`).

### MCTS (`cem_mcts_agent.py`) - Cem

Default settings, chosen with the tuning scripts below:

| Parameter | Default | Meaning |
|---|---|---|
| `iterations` | 1500 | simulations per move (`time_limit` caps by seconds instead) |
| `exploration` | 0.3 | UCB1 exploration constant c |
| `rollout_depth` | 0 | 0 = evaluate the leaf directly with the heuristic; > 0 = play that many rollout plies first |
| `wall_weight` | 0.25 | weight of the walls-left difference in the leaf evaluation |
| `wall_curve` | 1.0 | walls are valued as `walls_left ** wall_curve` (0.5 = conserve walls) |
| `sigmoid_slope` | -0.35 | the leaf value is `1 / (1 + exp(sigmoid_slope * score))`, score = path race + walls + tempo |
| `max_walls` | 10 | at the root, only the 10 walls with the best path-race gain are searched |
| `determinize_fog` | True | under fog, each iteration samples the hidden opponent's position |

Under fog of war the tree is shared by all sampled positions; an action that is
illegal in one sample is skipped for that iteration only and stays in the tree.
Opponent positions are only sampled from hidden cells that still connect to the
opponent's goal row, weighted toward where it was last seen.

## Tests and analyses

All scripts in `tests/` add the repo to `sys.path`, so they run without installing.

### Unit tests

```bash
python -m pytest              # tests/test_*.py (needs torch; the vs-baselines test needs models/go_ppo.pt)
```

| File | Description |
|---|---|
| `tests/test_learning_agent.py` | encoding, masks, mirrored seats, network heads, legal play, GAE, training runs and saves |
| `tests/test_learning_vs_baselines.py` | 10-game matches of the trained PPO agent vs random / greedy / minimax / MCTS |
| `tests/match_utils.py` | `play_match()` helper used by the test above |

### The three analyses (proposal p.5, "Results Expected")

Each agent plays every other agent in a full round robin: 6 agents (`mcts`,
`learning_la`, `minimax`, `learning`, `greedy`, `random`), 15 pairings, 100
games per pairing, alternating the starting player. Every agent therefore has
the same 5 opponents, so the pooled "overall" win rates are comparable.

The three scripts share one game cache in `results/games/` (git-ignored), so
whichever runs first plays the games and the other two reuse them. The cache
filename contains a hash of both agents' settings and model file, so changing an
agent's defaults or retraining a model replays the games automatically. Tables
print to the terminal and are saved as CSV and PNG in `results/`.

The analyses use `--seed 1` by default. The MCTS tuning scripts use seed 0, so
the reported results come from openings the tuning never saw.

Each analysis game starts with 4 random pawn moves (`--opening-plies 4`). Greedy,
minimax and both learning agents always play the same move in the same position,
so the opening is the only source of variety between two of them. 2 opening
moves allow only 9 openings (at most 18 different games per pairing with seats
alternating); 4 moves allow 100, so the 100 games per pairing are mostly distinct.
Self-play (`python -m quoridor --selfplay`) and the tuning scripts still default to 2.

| File | Description |
|---|---|
| `tests/head_to_head_analysis.py` | 1. Win rate %: per pairing and pooled per agent, 95% Wilson interval, split by moving first / second, avg game length, and a 6x6 win-rate matrix (`head_to_head_matrix.csv` / `.png`) |
| `tests/computational_analysis.py` | 2. Time per move (mean / median / p95), nodes expanded per decision, legal vs considered root actions (branching factor reduction), minimax effective branching factor b*. The committed timings come from `--fresh --workers 1` (one game at a time) |
| `tests/wall_usage_analysis.py` | 3. Walls per game, when the first wall goes down, early / mid / late share of walls, depletion curve, win rate per wall and by walls used |
| `tests/analysis_common.py` | Shared code: the pairings, playing and caching the games. Node counts come from `nodes` / `root_size` that minimax, MCTS and the learning agent store after every move |

```bash
python tests/head_to_head_analysis.py                   # 100 games x 15 pairings, then cached
python tests/computational_analysis.py                  # reuses the cache
python tests/wall_usage_analysis.py
python tests/head_to_head_analysis.py --games 20 --workers 4           # quick run
python tests/head_to_head_analysis.py --pairings minimax:greedy learning:greedy
python tests/computational_analysis.py --fresh --workers 1              # clean timing
```

Common flags: `--games`, `--pairings A:B ...` (agents: `minimax`, `mcts`,
`learning`, `learning_la`, `greedy`, `random`; `baseline` and `rl` are accepted
as aliases for `minimax` and `learning`), `--workers`, `--seed`,
`--opening-plies`, `--fog`, `--fresh` (replay instead of using the cache),
`--no-plots`. Pairings with MCTS are the slow ones (about 0.2-0.3 s per MCTS move
at 1500 iterations, depending on how many workers share the CPU).

### Tuning scripts

| File | Description | Output |
|---|---|---|
| `tests/mcts_analysis.py` | MCTS one-at-a-time sweeps of iterations, time limit, exploration, rollout depth, rollout epsilon and wall weight, vs greedy and minimax | `results/mcts_results.*`, `mcts_run.log` |
| `tests/mcts_wall_grid.py` | MCTS wall policy: linear vs sqrt `wall_curve` (W1), root wall cap `max_walls` (W2), exploration x `sigmoid_slope` (T1), vs minimax, greedy and `learning_la` | `results/mcts_wall_grid.*` |
| `tests/mcts_multivar_analysis.py` | MCTS 2-D grids (iterations x exploration, exploration x wall weight, iterations x wall weight, ...) shown as heatmaps | `results/mcts_multivar_results.*` |
| `tests/go_tuning_analysis.py` | learning agent: model file x lookahead x prior / value weights, vs greedy and minimax | `results/go_tuning.*` |

The CSV and log files in `results/` record the parameter values each run started
from (the defaults at the time), so they are kept as a record of the tuning.

## Conventions

| Thing | Convention |
|---|---|
| Cells | `(x, y)`, x = column 0..8 (a..i), y = row 0..8 (1..9), bottom-up |
| Players | 0 starts on row 0 → goal row 8 and moves first; 1 starts on row 8 → goal row 0 |
| Walls | centre `(cx, cy)` in 0..7, orientation `H` or `V`; notation `e3h` = lower-left cell + orientation |
| Actions | 0–80 pawn to cell `y*9+x`; 81–144 H wall `81+cy*8+cx`; 145–208 V wall `145+cy*8+cx` |
| Board obs | `board[y][x]`: −1 fog, 0 empty, 1 you, 2 opponent |
| Action mask under fog | while the opponent is hidden, a wall is only offered if it is legal wherever the opponent could be, so the mask cannot reveal its position (`GameState.observed_action_mask`) |

## Modules

- `engine.py`: rules, `GameState`, `RuleConfig`, fog of war, serialization
- `env.py`: `QuoridorEnv`, `SingleAgentEnv` (Gymnasium-style wrappers), `canonicalize_observation`, `observation_planes`
- `base_agents.py`: `Agent`, `BeliefAgent`, `RandomAgent`, `GreedyAgent`, `MinimaxAgent`
- `cem_mcts_agent.py`: `MCTSAgent` (UCB1 selection, heuristic leaf evaluation, fog determinization) - Developed by Cem Ozsumer
- `go_learning_agent.py`: PPO learning agent, its network and trainer - Developed by Gaurang Karpe
- `util.py`: the `AGENTS` registry, `make_agent()`, and `play_game()`, the one game loop used by self-play, the analyses, the tuning scripts and the tests
- `__main__.py`: command-line entry point (terminal play and `--selfplay`)
- `notation.py`: `e2` / `e3h` notation
- `render.py`: ASCII board, optionally through one player's fog

A new agent becomes available to self-play, the analyses and the browser once
it is added to `AGENTS` in `util.py`.

## Browser version

The browser version lives in `web/` and is separate from the Python package.

```bash
python web/server.py                       # opens http://127.0.0.1:8000
python web/server.py --port 8080 --no-browser
```

- `web/server.py` is a small standard-library HTTP server. It serves the page
  and answers bot-move requests with the **Python agents** (`make_agent()` and
  `AGENTS` from `quoridor/util.py`). For each move it replays the game with the
  Python engine, hands the agent `state.observation(player)` (so fog is applied
  by Python), and checks that the returned action is legal. One agent instance
  is kept per game, so agents that track the opponent's last known position
  keep that memory between moves.
- `web/quoridor.html` is the board UI. It keeps a JavaScript copy of the rules
  only to draw the board, show legal moves and check your clicks; it has no
  AI of its own. The opponent menu lists whatever agents the server reports.
- Settings: opponent agent or a second player on the same device, turn order,
  fog of war, choosing your start square, and showing the whole board.

The browser game turns on the last-chance rule (if Player 1 reaches the goal,
Player 2 gets one more move, and a draw if both arrive), which the CLI leaves
off. MCTS takes about a second per move in the browser at its default 1500
iterations, so expect a short wait on its turns.

Opening `quoridor.html` directly as a file still works for two players on one
device, but the bots need the server running.

## Learning agent (PPO) - Go (Gaurang)

Needs torch: `pip install -e ".[rl]"`.

```bash
python -m quoridor.go_learning_agent eval --opponent greedy --games 20     # uses models/go_ppo.pt
python -m quoridor --selfplay learning minimax --games 20
python -m quoridor.go_learning_agent train --out models/my_run.pt          # all stages, pure PPO
python -m quoridor.go_learning_agent train --warm-start 30000 --stages greedy --out models/ws.pt
python -m pytest tests/test_learning_agent.py
```

- Input: the 8 board planes from the agent's own point of view plus 2 planes
  with each player's BFS distance to the goal. Output: a score for each of the
  209 actions (illegal ones masked out) and a value between -1 and 1.
- Reward: +1 win / -1 loss / 0 draw, plus a small bonus for getting ahead in
  the shortest-path race.
- Training stages: random -> shortest-path runner -> greedy -> depth-1/2 minimax
  -> MCTS (300 iterations) -> self-play against older copies. Half the games in
  each stage are against earlier opponents so it doesn't forget, and games start
  with a few random moves. A copy is saved after every stage (`<out>_<stage>.pt`)
  because later stages sometimes made it worse, so we evaluate those and keep the best.
- Walls are limited to ones that cut the opponent's shortest path (fallback
  from the proposal, same walls minimax and MCTS look at). `--full-walls`
  turns this off.
- Under fog of war the network's input is built from the agent's belief state
  (opponent at its last known / guessed position), in training as in play.

### Longer training (parallel)

Training can continue from the current model and play games on many cores at once:

```bash
python -m quoridor.go_learning_agent train --resume models/go_ppo.pt --stages greedy minimax mcts selfplay \
    --workers 16 --games-per-iter 384 --iters 150 --lr 3e-4 --hours 4 --out models/go_ppo_long.pt
```

A copy is saved after every stage (`go_ppo_long_greedy.pt`, `..._minimax.pt`, ...) and the
latest model in `go_ppo_long.pt`; `--hours` stops cleanly when time runs out. The printed
win rate counts only games against the current stage's opponent.

### PPO + lookahead (`learning_la`)

Same trained network, but instead of playing its top move directly it tries its
top 10 moves one ply ahead and keeps the one with the best path race
(opponent distance - own distance). The network chooses which moves are checked;
its preference (`prior_weight`) and value head (`value_weight`) are not used in
the score, since tuning showed race-only scoring worked best. It is "PPO + 1-ply
search", not pure RL, so it is reported as a separate agent.

```bash
python -m quoridor --selfplay learning_la greedy --games 40
```

Tuning result (`results/go_tuning.csv`, 100 games per setting, 2 random opening
moves): with `go_ppo.pt`, lookahead 10 and race-only scoring won 79% vs greedy and
63% vs minimax, at a few ms per move.

Models in `models/`:

| File | How it was trained |
|---|---|
| `go_ppo.pt` (default) | the 4 h parallel run's model after its MCTS stage (same file as `go_ppo_long_mcts.pt`); best in `go_tuning_analysis.py` |
| `go_ppo_long*.pt` | the 4 h parallel run (resumed from `go_ppo_v1.pt`): one file per stage, latest in `go_ppo_long.pt` |
| `go_ppo_v1.pt` | earlier default: warm start copying 30k depth-2 minimax moves, then PPO against greedy |
| `go_ppo_pure_rl.pt` | pure PPO: random -> runner -> greedy, no warm start |

Head-to-head results against the other agents are in `results/head_to_head*.csv`.
