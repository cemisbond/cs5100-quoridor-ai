"""
Browser front end for the Quoridor agents.

Serves web/quoridor.html and answers the page's "what does the bot play?"
requests with the Python agents from the `quoridor` package (random, greedy,
minimax, mcts, learning, learning_la: everything registered in quoridor.util.AGENTS).
Only the standard library is used, and nothing in the package is modified.

    python web/server.py                 # http://127.0.0.1:8000, opens a browser tab
    python web/server.py --port 8080 --no-browser

API (JSON over HTTP, local use only)
    GET  /api/agents   -> {"agents": [{"name": "mcts", "label": "..."}, ...]}
    POST /api/move     {session, agent, player, rules, history}
                       -> {"action": 40, "notation": "e5", "think_ms": 812.4}

The server rebuilds the game by replaying `history` under `rules` with the
Python engine, gives the agent `state.observation(player)` (so fog of war is
applied by the Python code), and checks the returned action is legal. One
agent instance is kept per `session` so stateful agents (such as the belief
tracking in GreedyAgent / MinimaxAgent / MCTSAgent) persist across a game.
The page starts a new session for every new game and after every undo.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import threading
import time
import webbrowser
from collections import OrderedDict
from dataclasses import fields
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, Tuple

WEB_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(WEB_DIR)
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)   # import the local package without installing it

from quoridor.base_agents import Agent  # noqa: E402
from quoridor.engine import GameState, IllegalActionError, RuleConfig  # noqa: E402
from quoridor.notation import action_to_str  # noqa: E402
from quoridor.util import AGENTS, make_agent  # noqa: E402

# Display names for the opponent menu. Agents missing here still appear, under their key.
LABELS = {
    "random": "Random agent",
    "greedy": "Greedy agent (shortest path)",
    "minimax": "Minimax agent (depth-2 alpha-beta)",
    "mcts": "MCTS agent (Monte Carlo tree search)",
    "learning": "Learning agent (PPO policy network)",
    "learning_la": "Learning agent + 1-ply lookahead (PPO)",
}
ORDER = ["random", "greedy", "minimax", "mcts", "learning", "learning_la"]

MAX_SESSIONS = 64
MAX_BODY = 64 * 1024
RULE_FIELDS = {f.name: f for f in fields(RuleConfig)}


def agent_list():
    names = [n for n in ORDER if n in AGENTS] + sorted(n for n in AGENTS if n not in ORDER)
    return [{"name": n, "label": LABELS.get(n, n.replace("_", " ").title())} for n in names]


def parse_rules(raw) -> RuleConfig:
    """Build a RuleConfig from the page's rules object, ignoring unknown keys."""
    if not isinstance(raw, dict):
        raw = {}
    kwargs = {}
    for key, value in raw.items():
        f = RULE_FIELDS.get(key)
        if f is None:
            continue
        if f.type in ("bool", bool):
            kwargs[key] = bool(value)
        elif value is None:
            kwargs[key] = None
        else:
            kwargs[key] = int(value)
    return RuleConfig(**kwargs)


def build_agent(name: str, player: int, rules: RuleConfig) -> Agent:
    """Create an agent through the package's own make_agent()."""
    kwargs = {}
    if "rules" in inspect.signature(AGENTS[name].__init__).parameters:
        kwargs["rules"] = rules
    agent = make_agent(name, **kwargs)
    agent.reset(player)
    return agent


class Sessions:
    """A small LRU of live agents, keyed by the page's session id."""

    def __init__(self, limit: int = MAX_SESSIONS):
        self.limit = limit
        self.items: "OrderedDict[str, Tuple[Tuple, Agent, threading.Lock]]" = OrderedDict()
        self.lock = threading.Lock()

    def get(self, session: str, name: str, player: int, rules: RuleConfig):
        key = (name, player, rules)
        with self.lock:
            entry = self.items.get(session)
            if entry is None or entry[0] != key:
                entry = (key, build_agent(name, player, rules), threading.Lock())
                self.items[session] = entry
            self.items.move_to_end(session)
            while len(self.items) > self.limit:
                self.items.popitem(last=False)
            return entry[1], entry[2]


SESSIONS = Sessions()


def choose_move(body: Dict) -> Dict:
    session = str(body.get("session") or "")[:100]
    name = body.get("agent")
    player = body.get("player")
    history = body.get("history")
    if not session:
        raise ValueError("missing session id")
    if name not in AGENTS:
        raise ValueError(f"unknown agent {name!r}; choose from {sorted(AGENTS)}")
    if player not in (0, 1):
        raise ValueError("player must be 0 or 1")
    if not isinstance(history, list) or not all(isinstance(a, int) for a in history):
        raise ValueError("history must be a list of action indices")
    rules = parse_rules(body.get("rules"))

    try:
        state = GameState.replay(history, rules)
    except IllegalActionError as exc:
        raise ValueError(f"history is not a legal game: {exc}") from None
    if state.is_over:
        raise ValueError("the game is already over")
    if state.current != player:
        raise ValueError(f"it is player {state.current + 1}'s turn, not player {player + 1}'s")

    agent, agent_lock = SESSIONS.get(session, name, player, rules)
    with agent_lock:
        started = time.perf_counter()
        action = int(agent.act(state.observation(player)))
        think_ms = (time.perf_counter() - started) * 1000
    if not state.is_legal(action):
        raise RuntimeError(f"{name} agent returned illegal action {action}")
    return {"action": action, "notation": action_to_str(action), "think_ms": round(think_ms, 1)}


class Handler(SimpleHTTPRequestHandler):
    server_version = "QuoridorWeb/1.0"

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/agents":
            return self.send_json({"agents": agent_list()})
        if path in ("/", "/index.html"):
            self.path = "/quoridor.html"
        elif not path.endswith(".html"):
            # Only the page itself is public; server.py and the rest stay private.
            return self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        return super().do_GET()

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/api/move":
            return self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > MAX_BODY:
                raise ValueError("bad request size")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("expected a JSON object")
            return self.send_json(choose_move(body))
        except (ValueError, TypeError) as exc:
            return self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:  # agent crashed: report it to the page instead of hanging
            self.log_error("agent error: %r", exc)
            return self.send_json({"error": f"agent error: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def send_json(self, data, status=HTTPStatus.OK):
        payload = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def end_headers(self):
        if not getattr(self, "path", "").startswith("/api/"):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, fmt, *args):
        if getattr(self, "path", "").startswith("/api/move") or getattr(self.server, "verbose", False):
            super().log_message(fmt, *args)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Play the Python Quoridor agents in a browser.")
    ap.add_argument("--host", default="127.0.0.1", help="interface to bind (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8000, help="port to listen on (default: 8000)")
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    ap.add_argument("--verbose", action="store_true", help="log every request, not only bot moves")
    args = ap.parse_args(argv)

    try:
        server = ThreadingHTTPServer((args.host, args.port), partial(Handler, directory=WEB_DIR))
    except OSError as exc:
        sys.exit(f"Could not listen on {args.host}:{args.port} ({exc}). Try --port 8080.")
    server.daemon_threads = True
    server.verbose = args.verbose
    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '') else args.host}:{args.port}/"
    print(f"Quoridor web: {url}")
    print(f"Agents: {', '.join(a['name'] for a in agent_list())}")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(0.4, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
