"""Rules tests. Run with `pytest` or `python tests/test_engine.py`."""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quanridor.engine import (  # noqa: E402
    H, NUM_ACTIONS, PLAY, V, WN, GameState, IllegalActionError, RuleConfig,
    action_cell, cell_index, flip_action, is_move_action, is_wall_action,
    move_action, wall_action,
)
from quanridor.notation import action_to_str, str_to_action  # noqa: E402


def raises(exc_type, fn, *args):
    try:
        fn(*args)
    except exc_type:
        return True
    raise AssertionError(f"{exc_type.__name__} not raised")


def fixed(**kw):
    return GameState(RuleConfig(choose_start=False, **kw))


def move_set(s):
    return {action_cell(a) for a in s.legal_actions() if is_move_action(a)}


# -- setup ------------------------------------------------------------------

def test_setup_phase_offers_home_row_then_starts_play():
    s = GameState()
    assert s.legal_actions() == [move_action(x, 0) for x in range(9)]
    s.step(move_action(4, 0))
    assert s.current == 1
    assert s.legal_actions() == [move_action(x, 8) for x in range(9)]
    s.step(move_action(2, 8))
    assert s.phase == PLAY and s.current == 0 and s.turn == 0
    assert s.pos == [(4, 0), (2, 8)]


def test_fixed_start_skips_setup():
    s = fixed()
    assert s.phase == PLAY and s.pos == [(4, 0), (4, 8)]


# -- pawn movement ----------------------------------------------------------

def test_basic_moves_from_start():
    assert move_set(fixed()) == {(3, 0), (5, 0), (4, 1)}


def test_straight_jump():
    s = GameState.from_position([(4, 3), (4, 4)])
    assert move_set(s) == {(4, 5), (3, 3), (5, 3), (4, 2)}


def test_diagonal_jump_when_wall_behind_opponent():
    s = GameState.from_position([(4, 3), (4, 4)], walls=[(H, 4, 4)])
    assert move_set(s) == {(3, 4), (5, 4), (3, 3), (5, 3), (4, 2)}


def test_diagonal_jump_at_board_edge():
    s = GameState.from_position([(4, 7), (4, 8)])
    assert move_set(s) == {(3, 8), (5, 8), (3, 7), (5, 7), (4, 6)}


def test_walls_block_moves():
    s = GameState.from_position([(4, 0), (4, 8)], walls=[(H, 3, 0), (V, 4, 0)])
    assert move_set(s) == {(3, 0)}


# -- walls --------------------------------------------------------------------

def test_all_128_walls_legal_at_start():
    assert sum(is_wall_action(a) for a in fixed().legal_actions()) == 128


def test_wall_overlap_and_crossing_rejected():
    s = fixed()
    s.step(wall_action(H, 3, 3))
    assert not s.is_legal(wall_action(H, 3, 3))   # same slot
    assert not s.is_legal(wall_action(V, 3, 3))   # crossing
    assert not s.is_legal(wall_action(H, 2, 3))   # overlaps left half
    assert not s.is_legal(wall_action(H, 4, 3))   # overlaps right half
    assert s.is_legal(wall_action(H, 5, 3))       # touching end to end is fine
    assert s.is_legal(wall_action(V, 3, 2))       # T-junction is fine


def test_wall_cannot_seal_a_player():
    s = GameState.from_position([(0, 0), (8, 8)], walls=[(H, 0, 0)])
    assert not s.is_legal(wall_action(V, 1, 0))


def test_wall_count_and_exhaustion():
    s = fixed(walls_per_player=1)
    s.step(wall_action(H, 0, 4))
    assert s.walls_left == [0, 1]
    s.step(move_action(4, 7))
    assert all(is_move_action(a) for a in s.legal_actions())


def test_illegal_action_raises():
    s = fixed()
    raises(IllegalActionError, s.step, move_action(0, 5))
    raises(IllegalActionError, s.step, NUM_ACTIONS)


def test_pruned_wall_generation_matches_brute_force():
    rng = random.Random(7)
    for _ in range(25):
        s = fixed()
        for _ in range(rng.randint(5, 40)):
            if s.is_over:
                break
            acts = s.legal_actions()
            walls = [a for a in acts if is_wall_action(a)]
            s.step(rng.choice(walls) if walls and rng.random() < 0.6 else
                   rng.choice([a for a in acts if is_move_action(a)]))
        if s.is_over:
            continue
        fast = {a for a in s.legal_actions() if is_wall_action(a)}
        slow = set()
        if s.walls_left[s.current] > 0:
            for o, base in ((H, 81), (V, 145)):
                for cy in range(WN):
                    for cx in range(WN):
                        if not s._slot_free(o, cx, cy):
                            continue
                        s._set_blocks(o, cx, cy, 1)
                        if s.has_path(0) and s.has_path(1):
                            slow.add(base + cy * WN + cx)
                        s._set_blocks(o, cx, cy, 0)
        assert fast == slow


# -- fog of war -------------------------------------------------------------

def test_initial_fog():
    obs = fixed().observation(0)
    board = obs["board"]
    assert obs["opponent_position"] is None
    assert all(board[y][x] != -1 for y in range(5) for x in range(9))
    assert all(board[y][x] == -1 for y in range(5, 9) for x in range(9))
    assert board[0][4] == 1


def test_adjacent_opponent_is_visible():
    s = GameState.from_position([(4, 5), (4, 6)])
    assert s.observation(0)["opponent_position"] == (4, 6)


def test_wall_changes_visibility_for_both_players():
    s = fixed()
    s.step(wall_action(H, 4, 6))
    v0, v1 = s.visible_mask(0), s.visible_mask(1)
    assert v0[cell_index(4, 7)]                   # near cell: -1 + 2
    assert v0[cell_index(4, 8)]                   # far cell:  -1 + 1
    assert s.observation(0)["opponent_position"] == (4, 8)
    assert not v1[cell_index(5, 6)]               # opponent: +1 - 2


def test_no_fog_option():
    obs = fixed(fog_of_war=False).observation(0)
    assert obs["opponent_position"] == (4, 8)


def test_setup_choice_is_hidden():
    s = GameState()
    s.step(move_action(1, 0))
    assert s.observation(1)["opponent_position"] is None


# -- end of game ------------------------------------------------------------

def test_last_chance_draw():
    s = GameState.from_position([(4, 7), (3, 1)])
    s.step(move_action(4, 8))
    assert not s.is_over and s.pending_winner == 0 and s.current == 1
    s.step(move_action(3, 0))
    assert s.is_over and s.winner is None and s.end_reason == "both_reached"


def test_last_chance_then_player0_wins():
    s = GameState.from_position([(4, 7), (3, 4)])
    s.step(move_action(4, 8))
    s.step(move_action(3, 3))
    assert s.is_over and s.winner == 0


def test_player1_wins_immediately():
    s = GameState.from_position([(4, 4), (3, 1)], current=1)
    s.step(move_action(3, 0))
    assert s.is_over and s.winner == 1


def test_last_chance_disabled():
    s = GameState.from_position([(4, 7), (3, 1)], rules=RuleConfig(last_chance=False))
    s.step(move_action(4, 8))
    assert s.is_over and s.winner == 0


def test_max_turns_draw():
    s = fixed(max_turns=4)
    for a in (move_action(4, 1), move_action(4, 7), move_action(4, 0), move_action(4, 8)):
        s.step(a)
    assert s.is_over and s.winner is None and s.end_reason == "max_turns"


# -- encodings and serialization -------------------------------------------

def test_flip_is_an_involution():
    assert all(flip_action(flip_action(a)) == a for a in range(NUM_ACTIONS))


def test_flip_preserves_legality_in_mirrored_positions():
    walls = [(H, 2, 3), (V, 5, 1), (H, 6, 6)]
    mirrored = [(o, cx, WN - 1 - cy) for o, cx, cy in walls]
    a = GameState.from_position([(4, 2), (3, 7)], walls, current=0)
    b = GameState.from_position([(3, 1), (4, 6)], mirrored, current=1)
    assert {flip_action(x) for x in a.legal_actions()} == set(b.legal_actions())


def test_notation_roundtrip():
    assert all(str_to_action(action_to_str(a)) == a for a in range(NUM_ACTIONS))
    assert action_to_str(move_action(4, 0)) == "e1"
    assert action_to_str(wall_action(V, 4, 2)) == "e3v"


def test_random_games_terminate_and_replay():
    rng = random.Random(0)
    for _ in range(30):
        s = GameState()
        while not s.is_over:
            acts = s.legal_actions()
            moves = [a for a in acts if is_move_action(a)]
            walls = [a for a in acts if is_wall_action(a)]
            s.step(rng.choice(walls) if walls and rng.random() < 0.3 else rng.choice(moves))
            if s.phase == PLAY:
                assert s.has_path(0) and s.has_path(1)
        assert s.end_reason in ("goal", "both_reached", "max_turns")
        assert sum(s.walls_left) + len(s.walls()) == 20
        assert GameState.from_dict(s.to_dict()).snapshot() == s.snapshot()


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
