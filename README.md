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

Python 3.8+ with no required dependencies (`numpy` and `pytest` are optional extras).

```bash
pip install -e .              # optional; everything also runs from this folder
python -m quoridor            # play against the greedy bot in the terminal
python web/server.py          # play against the Python agents in a browser (see below)
```

### Play in the terminal

```bash
python -m quoridor --bot minimax --seat 2   # you move second, against minimax
python -m quoridor --fog --choose-start     # fog of war + pick your start square
python -m quoridor --fog --reveal           # fog on, but draw the whole board
```

Type a cell (`e2`) to move, a wall (`e3h`, `e3v`) to place one, `moves` to list
legal actions, `help`, or `quit`. Terminal play offers every registered agent:
`random`, `greedy`, `minimax`, `mcts` and `learning` (when torch is installed).

### Agent self-play

```bash
python -m quoridor --selfplay mcts greedy --games 20               # MCTS vs greedy
python -m quoridor --selfplay minimax greedy --games 20 --seed 0   # reproducible run
python -m quoridor --selfplay mcts minimax --games 10 --workers 4 --fog
```

Agents: `random`, `greedy`, `minimax`, `mcts`, `learning` (needs torch, see below). Seats alternate every game, and
games run in parallel processes (`--workers`, default: CPU count; `--workers 1`
runs them one after another). The summary prints win counts per agent, draws,
average plies and wall-clock time per game. Each game starts with 2 random pawn
moves (`--opening-plies`): greedy, minimax and the learning agent are
deterministic, so without them every game per seat would be an exact replay.

| Flag | Default | Meaning |
|---|---|---|
| `--bot` | `greedy` | terminal opponent: `random`, `greedy`, `minimax`, `mcts`, `learning` |
| `--seat` | `1` | your seat in terminal play (1 moves first) |
| `--selfplay A B` | off | play agent A against agent B instead of a human game |
| `--games` | `20` | number of self-play games |
| `--workers` | CPU count | parallel self-play processes |
| `--seed` | none | seed for reproducible self-play |
| `--opening-plies` | `2` | random pawn moves before the agents take over (`0` = standard start) |
| `--fog` | off | enable fog of war (default: classic Quoridor) |
| `--choose-start` | off | players pick their start square on the home row |
| `--reveal` | off | terminal play: draw the board without fog |

## Tests

The three analyses from the proposal (p.5, "Results Expected"). Each plays 100
games per pairing by default (baseline vs MCTS, baseline vs RL, MCTS vs RL;
baseline = depth-2 alpha-beta minimax), alternating the starting player. They
share one game cache in `results/games/`, so whichever runs first plays the
games and the other two reuse them. Tables print to the terminal and are saved
as CSV and PNG in `results/` (plots need `matplotlib`).

| File | Description |
|---|---|
| `tests/head_to_head_analysis.py` | 1. Win rate %: per pairing and pooled, 95% Wilson interval, split by moving first / second, avg game length |
| `tests/computational_analysis.py` | 2. Time per move (mean / median / p95), nodes expanded per decision, legal vs considered root actions (branching factor reduction), minimax effective branching factor b* |
| `tests/wall_usage_analysis.py` | 3. Walls per game, when the first wall goes down, early / mid / late share of walls, depletion curve, win rate per wall and by walls used |
| `tests/analysis_common.py` | Shared code: plays each pairing once and saves the games so all 3 scripts use the same ones. Node counts come from `nodes` / `root_size` that minimax, MCTS and the learning agent store after every move |

```bash
python tests/head_to_head_analysis.py                   # 100 games x 3 pairings, then cached
python tests/computational_analysis.py                  # reuses the cache
python tests/wall_usage_analysis.py
python tests/head_to_head_analysis.py --games 20 --workers 4           # quick run
python tests/head_to_head_analysis.py --pairings baseline:greedy rl:greedy
python tests/computational_analysis.py --fresh --workers 1              # clean timing
```

Common flags: `--games`, `--pairings A:B ...` (agents: `baseline`, `mcts`, `rl`,
`greedy`, `random`), `--workers`, `--seed`, `--opening-plies`, `--fog`,
`--fresh` (replay instead of using the cache), `--no-plots`. Pairings with MCTS
are the slow ones (about 0.5-1 s per MCTS move at 512 iterations).
`tests/x_*.py` are the earlier tests, kept for reference.

## Conventions

| Thing | Convention |
|---|---|
| Cells | `(x, y)`, x = column 0..8 (a..i), y = row 0..8 (1..9), bottom-up |
| Players | 0 starts on row 0 → goal row 8 and moves first; 1 starts on row 8 → goal row 0 |
| Walls | centre `(cx, cy)` in 0..7, orientation `H` or `V`; notation `e3h` = lower-left cell + orientation |
| Actions | 0–80 pawn to cell `y*9+x`; 81–144 H wall `81+cy*8+cx`; 145–208 V wall `145+cy*8+cx` |
| Board obs | `board[y][x]`: −1 fog, 0 empty, 1 you, 2 opponent |

## Modules

- `engine.py`: rules, `GameState`, `RuleConfig`, fog of war, serialization
- `env.py`: `QuoridorEnv`, `SingleAgentEnv`, `canonicalize_observation`, `observation_planes`
- `base_agents.py`: `RandomAgent`, `GreedyAgent`, `MinimaxAgent`
- `cem_mcts_agent.py`: `MCTSAgent` (UCB selection, shortest-path rollouts, fog determinization) - Developed by Cem Ozsumer
- `go_learning_agent.py`: PPO learning agent, its network and trainer - Developed by Gaurang Karpe
- `util.py`: the `AGENTS` registry, `make_agent()`, and `play_single_game()` (the worker used by parallel self-play)
- `__main__.py`: command-line entry point (terminal play and `--selfplay`)
- `notation.py`: `e2` / `e3h` notation, JS interop helpers to adjust
- `render.py`: ASCII board, optionally through one player's fog

A new agent becomes available to self-play and the browser once it is added to
`AGENTS` in `base_agents.py`.

## Browser version

The browser version lives in `web/` and is separate from the Python package:
it has its own entry point and nothing in `quoridor/` was changed for it.

```bash
python web/server.py                       # opens http://127.0.0.1:8000
python web/server.py --port 8080 --no-browser
```

- `web/server.py` is a small standard-library HTTP server. It serves the page
  and answers bot-move requests with the **Python agents** (`make_agent()` and
  `AGENTS` from `quoridor/base_agents.py`, including `MCTSAgent`). For each move
  it replays the game with the Python engine, hands the agent
  `state.observation(player)` (so fog is applied by Python), and checks that the
  returned action is legal. One agent instance is kept per game, so agents that
  track the opponent's last known position keep that memory between moves.
- `web/quoridor.html` is the board UI. It keeps a JavaScript copy of the rules
  only to draw the board, show legal moves and check your clicks; it has no
  AI of its own. The opponent menu lists whatever agents the server reports.
- Settings: opponent agent or a second player on the same device, turn order,
  fog of war, choosing your start square, and showing the whole board.

The browser game turns on the last-chance rule (if Player 1 reaches the goal,
Player 2 gets one more move, and a draw if both arrive), which the CLI leaves
off. MCTS takes a few seconds per move at its default 512 iterations, so expect
a short wait on its turns.

Opening `quoridor.html` directly as a file still works for two players on one
device, but the bots need the server running.

## Learning agent (PPO) - Go (Gaurang)

Needs torch: `pip install -e ".[rl]"`.

```bash
python -m quoridor.go_learning_agent eval --opponent greedy --games 20     # uses models/go_ppo.pt
python -m quoridor --selfplay learning minimax --games 20
python -m quoridor.go_learning_agent train --out models/my_run.pt          # all stages, pure PPO
python -m quoridor.go_learning_agent train --warm-start 30000 --stages greedy --out models/ws.pt
python tests/test_learning_agent.py
```

- Input: the 8 board planes from the agent's own point of view plus 2 planes
  with each player's BFS distance to the goal. Output: a score for each of the
  209 actions (illegal ones masked out) and a value between -1 and 1.
- Reward: +1 win / -1 loss / 0 draw, plus a small bonus for getting ahead in
  the shortest-path race.
- Training stages: random -> shortest-path runner -> greedy -> depth-1 minimax
  -> self-play against older copies. Half the games in each stage are against
  earlier opponents so it doesn't forget, and games start with a few random
  moves. A copy is saved after every stage (`<out>_<stage>.pt`) because later
  stages sometimes made it worse, so we evaluate those and keep the best.
- Walls are limited to ones that cut the opponent's shortest path (fallback
  from the proposal, same walls minimax and MCTS look at). `--full-walls`
  turns this off.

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
(opponent distance - own distance), with a small bonus for moves the network
prefers. It is "PPO + 1-ply search", not pure RL, so it is reported as a separate
agent. Scoring with the value head instead was tested and made it worse.

```bash
python -m quoridor --selfplay learning_la greedy --games 40
```

Quick check (2 random opening moves): about 35-45% vs greedy (pure PPO: 13%) and
about 12-17% vs minimax (pure PPO: 0%), at a few ms per move.

Models in `models/`:

| File | How it was trained |
|---|---|
| `go_ppo.pt` (default) | warm start copying 30k depth-2 minimax moves, then PPO against greedy |
| `go_ppo_pure_rl.pt` | pure PPO: random -> runner -> greedy, no warm start |

Results (20 games, seats alternating, 2 random opening moves):

| Model | vs random | vs greedy | vs minimax (d2) | vs MCTS | ms/move |
|---|---|---|---|---|---|
| `go_ppo.pt` | 20-0 | 3-17 | 0-20 | 0-9, 1 draw (10 games) | ~3 |
| `go_ppo_pure_rl.pt` | 18-0 (2 draws) | 0-20 | 0-20 | - | ~3 |

Both trained for about an hour on a 2-core CPU, so they are still much weaker
than the search agents. Longer training (GPU / cluster) is the next step.
