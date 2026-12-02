"""Plays games between agents outside the simulator, fast enough for a GA.

The GA talks to your agent through three attributes, set right after the agent is created:
    agent.weights     - the dict of weights to use (your eval must read self.weights)
    agent.time_limit  - seconds per move the search should use (much less than 2.0 for speed)
    agent.max_depth   - optional depth cap; None means "no cap, use the time limit"
Your agent should read them with defaults, so the tournament (which never sets them) still works:
    self.weights = dict(EVAL_WEIGHTS)                     # in __init__
    limit = getattr(self, "time_limit", STEP_TIME_LIMIT - 0.2)
    depth_cap = getattr(self, "max_depth", None)
"""
import importlib
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # the project folder
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np                                                       # noqa: E402
from helpers import (new_game, execute_move, check_winner,               # noqa: E402
                     check_move_validity, copy_state, random_move)
from constants import MAX_PLIES, MAX_STRIKES                             # noqa: E402

_CLASS_CACHE = {}


def load_class(spec):
    """'agents.student_agent:StudentAgent' -> the class."""
    if spec not in _CLASS_CACHE:
        module, name = spec.split(":")
        _CLASS_CACHE[spec] = getattr(importlib.import_module(module), name)
    return _CLASS_CACHE[spec]


def make_agent(kind, weights, cfg):
    """kind: 'greedy', 'random', or 'tuned' (your agent with `weights`)."""
    if kind == "greedy":
        return load_class("agents.greedy_agent:GreedyAgent")()
    if kind == "random":
        return load_class("agents.random_agent:RandomAgent")()
    agent = load_class(cfg["agent"])()
    agent.weights = dict(weights)
    agent.time_limit = cfg["time_limit"]
    agent.max_depth = cfg["max_depth"]
    return agent


def play_game(agent_1, agent_2, seed):
    """Play one game from the start position of `seed`. agent_1 is player 1.

    Like the referee: an illegal move, an exception or a None move is a strike and a random
    legal move is played instead; the 4th strike loses. Time is measured but not enforced.
    Returns (winner, plies, slowest_move_seconds, strikes) - winner 0 is a draw.
    """
    board, reserves, _, _ = new_game(seed)
    agents = {1: agent_1, 2: agent_2}
    strikes = {1: 0, 2: 0}
    slowest = 0.0
    rng = np.random.default_rng(seed)
    for ply in range(MAX_PLIES):
        p, q = (1, 2) if ply % 2 == 0 else (2, 1)
        b, r = copy_state(board, reserves)
        t0 = time.perf_counter()
        try:
            move = agents[p].step(b, r, p, q)
        except Exception:
            move = None
        slowest = max(slowest, time.perf_counter() - t0)
        if not check_move_validity(board, reserves, p, move):
            strikes[p] += 1
            if strikes[p] > MAX_STRIKES:
                return q, ply + 1, slowest, strikes
            move = random_move(board, reserves, p, rng)
        execute_move(board, reserves, p, move)
        winner = check_winner(board, p)
        if winner:
            return winner, ply + 1, slowest, strikes
    return 0, MAX_PLIES, slowest, strikes


def play_match(job):
    """One game for the GA; runs in a worker process.

    job = (index, weights, opp_kind, opp_weights, seed, seat, cfg)
    Returns (index, points for the tuned side: 1 win / 0.5 draw / 0 loss, game info dict).
    """
    index, weights, opp_kind, opp_weights, seed, seat, cfg = job
    me = make_agent("tuned", weights, cfg)
    opp = make_agent("tuned" if opp_kind == "champion" else opp_kind, opp_weights, cfg)
    a1, a2 = (me, opp) if seat == 1 else (opp, me)
    winner, plies, slowest, strikes = play_game(a1, a2, seed)
    points = 1.0 if winner == seat else 0.5 if winner == 0 else 0.0
    return index, points, {"plies": plies, "slowest": slowest, "strikes": strikes[seat]}
