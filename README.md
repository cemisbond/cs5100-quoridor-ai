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
legal actions, `help`, or `quit`. Terminal play offers `random`, `greedy` and
`minimax`; the MCTS agent is available in self-play and in the browser.

### Agent self-play

```bash
python -m quoridor --selfplay mcts greedy --games 20               # MCTS vs greedy
python -m quoridor --selfplay minimax greedy --games 20 --seed 0   # reproducible run
python -m quoridor --selfplay mcts minimax --games 10 --workers 4 --fog
```

Agents: `random`, `greedy`, `minimax`, `mcts`. Seats alternate every game, and
games run in parallel processes (`--workers`, default: CPU count; `--workers 1`
runs them one after another). The summary prints win counts per agent, draws,
average plies and wall-clock time per game.

| Flag | Default | Meaning |
|---|---|---|
| `--bot` | `greedy` | terminal opponent: `random`, `greedy`, `minimax` |
| `--seat` | `1` | your seat in terminal play (1 moves first) |
| `--selfplay A B` | off | play agent A against agent B instead of a human game |
| `--games` | `20` | number of self-play games |
| `--workers` | CPU count | parallel self-play processes |
| `--seed` | none | seed for reproducible self-play |
| `--fog` | off | enable fog of war (default: classic Quoridor) |
| `--choose-start` | off | players pick their start square on the home row |
| `--reveal` | off | terminal play: draw the board without fog |

## Tests

| File | Description |
|---|---|
| `tests/head_to_head_analysis.py` | |
| `tests/wall_usage_analysis.py` | |
| `tests/computational_analysis.py` | |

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
- `base_agents.py`: `RandomAgent`, `GreedyAgent`, `MinimaxAgent`, the `AGENTS` registry and `make_agent()`
- `cem_mcts_agent.py`: `MCTSAgent` (UCB selection, shortest-path rollouts, fog determinization) - Developed by Cem Ozsumer
- `go_learning_agent.py`: PPO learning agent (in progress) - Developed by Gaurang Karpe
- `selfplay.py`: `play_single_game()`, the worker used by parallel self-play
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
