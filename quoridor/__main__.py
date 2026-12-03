"""
Command-line entry point.

    python -m quoridor                         # you (Player 1) vs the greedy bot
    python -m quoridor --bot minimax --seat 2  # you play second against minimax
    python -m quoridor --reveal                # turn the fog off in the display
    python -m quoridor --selfplay greedy random --games 50
"""

from __future__ import annotations

import argparse
import time
from typing import Optional

from .base_agents import make_agent
from .engine import OVER, SETUP, GameState, IllegalActionError, RuleConfig, is_move_action
from .notation import action_to_str, str_to_action
from .render import render_ascii

HELP = """Commands:
  e2      move your pawn to e2 (during setup: choose your start cell)
  e3h     horizontal wall between rows 3 and 4, covering columns e and f
  e3v     vertical wall between columns e and f, covering rows 3 and 4
  moves   list your legal actions
  help    show this text
  quit    leave the game"""


def play_human(bot_name: str, human: int, reveal: bool, seed: Optional[int], rules: RuleConfig) -> None:
    state = GameState(rules)
    bot = make_agent(bot_name, seed=seed)
    bot.reset(1 - human)
    print(HELP)
    while state.phase != OVER:
        if state.current == human:
            print()
            print(render_ascii(state, None if reveal else human))
            text = input(f"Player {human + 1}> ").strip().lower()
            if text in ("quit", "exit", "q"):
                return
            if text in ("help", "?"):
                print(HELP)
                continue
            if text == "moves":
                print(" ".join(action_to_str(a) for a in state.legal_actions()))
                continue
            try:
                state.step(str_to_action(text))
            except (ValueError, IllegalActionError) as exc:
                print(f"Not allowed: {exc}")
        else:
            was_setup = state.phase == SETUP
            a = bot.act(state.observation(state.current))
            state.step(a)
            if was_setup:
                print("The bot chose its start cell.")
            elif is_move_action(a):
                seen = reveal or state.is_visible(human, state.pos[1 - human])
                print(f"The bot moved to {action_to_str(a)}." if seen else "The bot moved (hidden by fog).")
            else:
                print(f"The bot placed a wall at {action_to_str(a)}.")
    print()
    print(render_ascii(state))


def selfplay(a_name: str, b_name: str, games: int, seed: Optional[int], rules: RuleConfig) -> None:
    wins = {a_name + " (A)": 0, b_name + " (B)": 0, "draw": 0}
    turns, started = 0, time.perf_counter()
    for g in range(games):
        a_seat = g % 2  # alternate seats for fairness
        agents = [None, None]
        agents[a_seat] = make_agent(a_name, seed=None if seed is None else seed + 2 * g)
        agents[1 - a_seat] = make_agent(b_name, seed=None if seed is None else seed + 2 * g + 1)
        agents[0].reset(0)
        agents[1].reset(1)
        state = GameState(rules)
        while state.phase != OVER:
            state.step(agents[state.current].act(state.observation(state.current)))
        turns += state.turn
        if state.winner is None:
            wins["draw"] += 1
        elif state.winner == a_seat:
            wins[a_name + " (A)"] += 1
        else:
            wins[b_name + " (B)"] += 1
    elapsed = time.perf_counter() - started
    print(f"{games} games, avg {turns / max(games, 1):.1f} plies, {elapsed / max(games, 1):.3f}s per game")
    for k, v in wins.items():
        print(f"  {k:<16} {v}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="quoridor", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bot", default="greedy", choices=["random", "greedy", "minimax", "mcts", "learning"])
    ap.add_argument("--seat", type=int, default=1, choices=[1, 2], help="your seat (1 moves first)")
    ap.add_argument("--reveal", action="store_true", help="draw the board without fog")
    ap.add_argument("--fog", action="store_true", help="enable fog of war (default: classic Quoridor)")
    ap.add_argument("--choose-start", action="store_true", help="let players pick their start cell")
    ap.add_argument("--selfplay", nargs=2, metavar=("BOT_A", "BOT_B"))
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args(argv)
    rules = RuleConfig(fog_of_war=args.fog, choose_start=args.choose_start)
    if args.selfplay:
        selfplay(args.selfplay[0], args.selfplay[1], args.games, args.seed, rules)
    else:
        play_human(args.bot, args.seat - 1, args.reveal, args.seed, rules)


if __name__ == "__main__":
    main()
