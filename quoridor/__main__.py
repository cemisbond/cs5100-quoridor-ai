"""
Quick Start Guide - Refer to README.md for further details
    python -m quoridor                                      # you (Player 1) vs the greedy bot
    python -m quoridor --bot minimax --seat 2               # you play second against minimax
    python -m quoridor --reveal                             # turn the fog off in the display
    python -m quoridor --selfplay greedy random --games 50  #Selfplay between greedy and random agent for 50 games
"""

import argparse
import time
from typing import Optional
from concurrent.futures import ProcessPoolExecutor, as_completed
import os

#QUORIDOR IMPORTS
from .engine import OVER, SETUP, GameState, IllegalActionError, RuleConfig, is_move_action
from .notation import action_to_str, str_to_action
from .render import render_ascii
from .util import AGENTS, DEFAULT_OPENING_PLIES, make_agent, play_single_game

#COMMAND - HELP TEXT
HELP = """Guide:
    * e2      move your pawn to e2 (during setup: choose your start cell)
    * e3v     vertical wall between columns e and f, covering rows 3 and 4
    * e3h     horizontal wall between rows 3 and 4, covering columns e and f
    * moves   list your legal actions
    * help    show this text
    * quit    leave the game
"""

#HUMAN PLAYER FUNCTION - USED FOR TESTING
def play_human(bot_name: str, human: int, reveal: bool, seed: Optional[int], rules: RuleConfig) -> None:
    #Import the rulset from engine.py
    state = GameState(rules)  
    # Pass the game's rules (fog, choose-start) to agents that model the board themselves
    kwargs = {"rules": rules} if "rules" in inspect.signature(AGENTS[bot_name].__init__).parameters else {}
    bot = make_agent(bot_name, seed=seed, rules=rules)
    bot.reset(1 - human)
    #PRINT GUIDE
    print(HELP)
    
    #PLAYER NAMES - FOR ASCII RENDERING
    p1 = "HUMAN" if human == 0 else bot_name.upper()
    p2 = "HUMAN" if human == 1 else bot_name.upper()

    #PLAY LOOP
    while state.phase != OVER:
        if state.current == human:
            print()
            print(render_ascii(state, None if reveal else human, player1=p1, player2=p2))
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
    print(render_ascii(state, player1=p1, player2=p2))


#SELFPLAY - TWO AGENTS PLAY AGAINST ONE ANOTHER
def selfplay(
    a_name: str,                                #BOT A
    b_name: str,                                #BOT B
    games: int,                                 #NUM OF GAMES
    seed: Optional[int],                        #SET SEED
    rules: RuleConfig,                          #RULE CONFIG
    workers: Optional[int] = None,              #NUMBER OF PARALLEL WORKERS (DEPENDS ON CPU COUNT)
    opening_plies: int = DEFAULT_OPENING_PLIES, #Number of random opening pawn moves played before the bots take over so deterministic agents don't replay the exact same game every time.
) -> None:
    wins = {a_name + " (A)": 0, b_name + " (B)": 0, "draw": 0} #Generate Scroboard
    turns, started = 0, time.perf_counter() #Generate counter for turns and time

    max_workers = min(games, workers or os.cpu_count() or 1) #set workers based on specified values - OS CPU count is used if found, or defaults to 1

    #SEQUENTIAL OR PARALLEL EXECUTION
    if max_workers <= 1:
        results = (play_single_game(g, a_name, b_name, seed, rules, opening_plies) for g in range(games))
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(play_single_game, g, a_name, b_name, seed, rules, opening_plies)
                for g in range(games)
            ]
            results = (f.result() for f in as_completed(futures))

    #TALLYING RESULTS
    for winner, a_seat, game_turns in results:
        turns += game_turns
        if winner is None:
            wins["draw"] += 1
        elif winner == a_seat:
            wins[a_name + " (A)"] += 1
        else:
            wins[b_name + " (B)"] += 1

    #TIMER & SUMMARY OF WINS
    elapsed = time.perf_counter() - started
    print(
        f"{games} games ({max_workers} workers), "
        f"avg {turns / max(games, 1):.1f} plies, "
        f"{elapsed:.2f}s total ({elapsed / max(games, 1):.3f}s wall/game)"
    )
    for k, v in wins.items():
        print(f"  {k:<16} {v}")

#MAIN FUNCTION - CLI FLAGS
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="quoridor", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bot", default="greedy", choices=list(AGENTS),
                    help="terminal opponent (learning is listed only when torch is installed)")
    ap.add_argument("--seat", type=int, default=1, choices=[1, 2], help="your seat (1 moves first)")
    ap.add_argument("--reveal", action="store_true", help="draw the board without fog")
    ap.add_argument("--fog", action="store_true", help="enable fog of war (default: classic Quoridor)")
    ap.add_argument("--choose-start", action="store_true", help="let players pick their start cell")
    ap.add_argument("--selfplay", nargs=2, metavar=("BOT_A", "BOT_B"))
    ap.add_argument("--workers", type=int, default=None, help="number of parallel processes (default: CPU count)")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--opening-plies", type=int, default=DEFAULT_OPENING_PLIES,
                    help="random pawn moves before the agents take over (0 = standard start)")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args(argv)
    rules = RuleConfig(fog_of_war=args.fog, choose_start=args.choose_start)
    if args.selfplay:
        for name in args.selfplay:
            if name not in AGENTS:
                ap.error(f"unknown agent {name!r}; choose from {', '.join(AGENTS)}")
        selfplay(args.selfplay[0], args.selfplay[1], args.games, args.seed, rules, args.workers,
                 args.opening_plies)
    else:
        play_human(args.bot, args.seat - 1, args.reveal, args.seed, rules)


if __name__ == "__main__":
    main()
