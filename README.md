# quoridor-py

A dependency-free Python port of the rules of
[quoridor](https://github.com/marcpinet/quoridor) (Quoridor with fog of war),
built for AI agent development: fast copyable state, a fixed action space with
masks, fog-filtered observations, self-play environments, and baseline bots.

> **Status.** The JS source files could not be read while this port was written,
> so the rules are standard Quoridor plus a visibility-score fog of war. Every
> rule that might differ from the original is a field in `RuleConfig` (or the
> function `wall_visibility_footprint`). See `CONVERSION_CHECKLIST.md`, section 2,
> for what to verify.

## Quick start

```bash
pip install -e .            # or just run from this folder; no dependencies
python -m quoridor         # play against the greedy bot in the terminal
python -m quoridor --selfplay minimax greedy --games 20
python tests/test_engine.py && python tests/test_env_agents.py   # or: pytest
```

```python
from quoridor import QuoridorEnv, RandomAgent, MinimaxAgent, SingleAgentEnv

env = QuoridorEnv(canonical=True)          # self-play, player-relative view
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(env.legal_actions()[0])

env = SingleAgentEnv(MinimaxAgent(depth=2), agent_player=0)
obs, info = env.reset(seed=0)
mask = obs["action_mask"]                   # 209 booleans
```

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
- `cem_mcts_agent.py`: MCTS agent (in progress)
- `go_learning_agent.py`: learning agent (in progress)
- `notation.py`: `e2` / `e3h` notation, JS interop helpers to adjust
- `render.py`: ASCII board, optionally through one player's fog

## Browser version

`web/quoridor.html` is a self-contained page (no install) with the same rules,
coordinates and bots, ported to JavaScript and checked ply by ply against this
package. Open it in any browser to play against the bots or a second person.
