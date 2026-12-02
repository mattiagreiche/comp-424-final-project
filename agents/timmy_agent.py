"""Timmy's agent: iterative-deepening alpha-beta search + the weighted evaluation.

To submit: copy this whole file into agents/student_agent.py and change the decorator
string below from "timmy_agent" to "student_agent" (rule C-04). It registers as
"timmy_agent" here so it can be loaded next to student_agent without a name clash.

Run it:  python simulator.py --player_1 agents/timmy_agent.py --player_2 greedy_agent
"""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view,
                     LINES, has_line)
from constants import *
import numpy as np
import time
from helpers import state_key


WIN_SCORE = 100000

HEURISTIC_WEIGHTS = {
    'WIN': 100000,
    'LOSS': -100000,
    'LINE1': 0.152,
    'LINE2': 15.743,
    'LINE3': 21.936,
    'THREAT': 229.611,
    'FORK': 236.336,
    'TEMPO': 1133.164,
    'SECURE': 4.987,
    'VULNERABLE': -15.871,
    'PIN': -50.073,
    'REINFORCED': 14.907,
    'BURIED': 16.042,
    'POSITION': 4.831,
    'RESERVE_L': 26.829,
    'RESERVE_M': 15.0,
    # Draws: how much worse than "even" a draw is for us. A draw scores -CONTEMPT instead of 0,
    # so when we are ahead the search avoids repeating positions and keeps playing for the win;
    # when we are clearly behind (score below -CONTEMPT) it still happily takes a draw.
    'CONTEMPT': 50.0,
}



class SearchTimeout(Exception):
    """Raised inside the search when the time for this move is used up."""


# Transposition-table flags: is the stored value exact, a lower bound or an upper bound?
EXACT, LOWER, UPPER = 0, 1, 2


@register_agent("timmy_agent")           # change to "student_agent" when copying into student_agent.py
class StudentAgent(Agent):

    # =========================================================== evaluation (yours, unchanged)

    def piece_below(self, stack, size):
        for s in range(size - 1, -1, -1):
            if stack[s] != EMPTY:
                return stack[s]
        return EMPTY

    def largest_reserve(self, res, p):
        for s in (LARGE, MEDIUM, SMALL):
            if res[p][s] > 0:
                return s
        return -1

    def score_position(self, owners, sizes, stacks, res, p, q):
        """ Count features of the board for player p"""
        # Initialize dict that holds the occurences of each defined feature
        features = {"LINE1": 0, "LINE2": 0, "LINE3": 0, "THREAT": 0, "FORK": 0, "SECURE": 0,
             "VULNERABLE": 0, "PIN": 0, "REINFORCED": 0, "BURIED": 0, "POSITION": 0,
             "RESERVE_L": res[p][LARGE], "RESERVE_M": res[p][MEDIUM]}

        # Top layer pieces for p
        p_top, q_sizes = [], []
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if owners[r][c] == p:
                    s = sizes[r][c]
                    p_top.append((r, c, s, self.piece_below(stacks[r][c], s) == p))
                elif owners[r][c] == q:
                    q_sizes.append(sizes[r][c])

        reserve_p = self.largest_reserve(res, p)
        q_cover = max([self.largest_reserve(res, q)] + q_sizes)

        win_squares = set()
        for line in self.viable_lines:
            in_line = [cell for cell in line if owners[cell[0]][cell[1]] == p]
            k = len(in_line)
            contested = any(owners[r][c] == q for (r, c) in line)
            if not contested and 1 <= k <= 3:
                features["LINE%d" % k] += 1
                if k >= 2:
                    features["SECURE"] += sum(1 for (r, c) in in_line if sizes[r][c] >= q_cover)

            if k ==3:
                (er, ec), = [cell for cell in line if cell not in in_line]
                top = sizes[er][ec]
                best = reserve_p
                for (r, c, s, reinforced) in p_top:
                    if (r, c) not in in_line or reinforced:
                        best = max(best, s)
                if best > top:
                    win_squares.add((er, ec))

        features["THREAT"] = len(win_squares)
        features["FORK"] =1 if len(win_squares) >= 2 else 0

        for (r, c, s, reinforced) in p_top:
            features["POSITION"] += self.position_viability[(r, c)]
            if s < q_cover:
                features["VULNERABLE"] += 1
            if reinforced:
                features["REINFORCED"] += 1
            stack = stacks[r][c]
            features["BURIED"] += sum(1 for t in range(s) if stack[t] == q)
            if self.piece_below(stack, s) == q:
                for line in self.line_concentration[(r, c)]:
                    if all(cell == (r, c) or owners[cell[0]][cell[1]] == q for cell in line):
                        features["PIN"] += 1
                        break
        return features, len(win_squares)

    def depth_score(self, winner, depth):
        if winner == self.me:
            return self.weights["WIN"] - depth
        if winner == self.opp:
            return self.weights["LOSS"] + depth
        return self.draw_score()

    def draw_score(self):
        """Score of a draw (the 100-ply cap, or a repeated position) from our point of view."""
        return -self.weights.get("CONTEMPT", 0.0)

    def eval(self, board, reserves, to_move, depth=0):
        winner = check_winner(board, 3 - to_move)
        if winner:
            return self.depth_score(winner, depth)

        owners_np, sizes_np = top_view(board)
        owners, sizes = owners_np.tolist(), sizes_np.tolist()
        stacks, res = board.tolist(), reserves.tolist()
        score = 0

        my_position, my_threats = self.score_position(owners, sizes, stacks, res, self.me, self.opp)
        opp_position, opp_threats = self.score_position(owners, sizes, stacks, res, self.opp, self.me)

        w = self.weights
        for name, value in my_position.items():
            score += w[name] * (value - opp_position[name])

        if to_move == self.me and my_threats:
            score += w["TEMPO"]
        elif to_move == self.opp and opp_threats:
            score -= w["TEMPO"]
        return score
    

    def precompute(self, board):
        # Check for the number of viable lines and the concentration of them at each cell position
        obs = tuple(int(x) for x in np.argwhere(board[:, :, 0] == OBSTACLE)[0])
        self.viable_lines = [line for line in LINES[WIN_LENGTH] if obs not in line]
        self.line_concentration = {(r, c): [] for r in range(BOARD_SIZE) for c in range(BOARD_SIZE)}
        for line in self.viable_lines:
            for position in line:
                self.line_concentration[position].append(line)
        self.position_viability = {position: len(lines) for position, lines in self.line_concentration.items()}


    # =========================================================== search

    def apply_move(self, move, p):
        """Play `move` for player p on self.b / self.r in place (fast, no legality check:
        every move comes from get_valid_moves)."""
        dr, dc = move.dest
        if move.src is None:
            self.r[p, move.size] -= 1
        else:
            sr, sc = move.src
            self.b[sr, sc, move.size] = EMPTY
        self.b[dr, dc, move.size] = p

    def undo_move(self, move, p):
        """Exactly reverse apply_move."""
        dr, dc = move.dest
        self.b[dr, dc, move.size] = EMPTY
        if move.src is None:
            self.r[p, move.size] += 1
        else:
            sr, sc = move.src
            self.b[sr, sc, move.size] = p

    def to_tt(self, value, ply):
        """Win/loss scores depend on distance from the root; store them relative to this node."""
        if value > self.mate_bound:
            return value + ply
        if value < -self.mate_bound:
            return value - ply
        return value

    def from_tt(self, value, ply):
        if value > self.mate_bound:
            return value - ply
        if value < -self.mate_bound:
            return value + ply
        return value

    def order_moves(self, moves, tt_move):
        """Best guess first: the transposition-table move, then moves that caused cutoffs
        before (history heuristic). Good ordering makes alpha-beta prune far more."""
        h = self.history
        moves.sort(key=lambda m: h.get(m, 0), reverse=True)
        if tt_move is not None and tt_move in moves:
            moves.remove(tt_move)
            moves.insert(0, tt_move)
        return moves

    def alphabeta(self, depth, alpha, beta, to_move, ply, game_ply):
        """Minimax value of the position self.b / self.r with `to_move` to play.

        depth    - plies left before calling the eval
        ply      - plies from the root (for faster-win scoring)
        game_ply - plies played in the real game, for the 100-ply draw
        Max nodes are self.me's turns, min nodes the opponent's.
        """
        self.nodes += 1
        if (self.nodes & 511) == 0 and time.perf_counter() > self.deadline:
            raise SearchTimeout
        if game_ply >= MAX_PLIES:
            return self.draw_score()                          # draw by the ply cap
        if depth == 0:
            return self.eval(self.b, self.r, to_move, ply)

        key = state_key(self.b, self.r, to_move)
        entry = self.tt.get(key)
        tt_move = None
        if entry is not None:
            e_depth, e_flag, e_value, tt_move = entry
            if e_depth >= depth:
                v = self.from_tt(e_value, ply)
                if e_flag == EXACT:
                    return v
                if e_flag == LOWER and v >= beta:
                    return v
                if e_flag == UPPER and v <= alpha:
                    return v

        moves = get_valid_moves(self.b, self.r, to_move)
        if not moves:                                         # rule 30: no move = loss
            return self.depth_score(3 - to_move, ply)
        self.order_moves(moves, tt_move)

        maximizing = (to_move == self.me)
        alpha0, beta0 = alpha, beta
        best_value = -float("inf") if maximizing else float("inf")
        best_move = moves[0]
        for move in moves:
            self.apply_move(move, to_move)
            winner = check_winner(self.b, to_move)
            if winner:
                value = self.depth_score(winner, ply + 1)
            else:
                value = self.alphabeta(depth - 1, alpha, beta, 3 - to_move, ply + 1, game_ply + 1)
            self.undo_move(move, to_move)

            if maximizing:
                if value > best_value:
                    best_value, best_move = value, move
                alpha = max(alpha, value)
            else:
                if value < best_value:
                    best_value, best_move = value, move
                beta = min(beta, value)
            if alpha >= beta:                                 # cutoff: remember this good move
                self.history[move] = self.history.get(move, 0) + depth * depth
                break

        if best_value <= alpha0:
            flag = UPPER
        elif best_value >= beta0:
            flag = LOWER
        else:
            flag = EXACT
        self.tt[key] = (depth, flag, self.to_tt(best_value, ply), best_move)
        return best_value

    def search_root(self, depth, moves, game_ply):
        """Search every root move to `depth`. Returns (best move, its value, all values)."""
        alpha, beta = -float("inf"), float("inf")
        best_move, best_value = moves[0], -float("inf")
        values = {}
        for move in moves:
            self.apply_move(move, self.me)
            winner = check_winner(self.b, self.me)
            if winner:
                value = self.depth_score(winner, 1)
            else:
                value = self.alphabeta(depth - 1, alpha, beta, self.opp, 1, game_ply + 1)
                # Going back to a position we have already had makes no progress: charge the
                # contempt once per earlier visit, so we only repeat when nothing else is as good.
                seen = self.game_seen.get(state_key(self.b, self.r, self.opp), 0)
                value -= seen * self.weights.get("CONTEMPT", 0.0)
            self.undo_move(move, self.me)
            values[move] = value
            if value > best_value:
                best_value, best_move = value, move
            alpha = max(alpha, value)
        return best_move, best_value, values

    def choose_move(self, board, reserves, game_ply, start):
        """Iterative deepening: search depth 1, 2, 3, ... and keep the result of the deepest
        search that finished before the time ran out."""
        budget = getattr(self, "time_limit", None) or (STEP_TIME_LIMIT - 0.35)
        max_depth = getattr(self, "max_depth", None) or 64
        self.deadline = start + budget
        self.mate_bound = abs(self.weights["WIN"]) // 2
        if len(self.tt) > 400_000:                            # keep memory well under 500 MB
            self.tt.clear()

        moves = get_valid_moves(board, reserves, self.me)
        if len(moves) == 1:
            return moves[0]
        # An immediate win needs no search.
        for move in moves:
            b, r = copy_state(board, reserves)
            execute_move(b, r, self.me, move)
            if check_winner(b, self.me) == self.me:
                return move

        best_move = moves[0]
        values = {}
        for depth in range(1, max_depth + 1):
            # previous depth's best move first, then the others by their previous value
            moves.sort(key=lambda m: values.get(m, -float("inf")), reverse=True)
            if best_move in moves:
                moves.remove(best_move)
                moves.insert(0, best_move)
            self.b, self.r = copy_state(board, reserves)     # scratch copy: a timeout leaves it dirty
            try:
                move, value, values = self.search_root(depth, moves, game_ply)
            except SearchTimeout:
                break
            best_move = move
            self.last_depth = depth
            if abs(value) > self.mate_bound:                  # forced win or loss found: done
                break
            # the next depth costs several times this one: don't start it without the time
            if time.perf_counter() - start > 0.4 * budget:
                break
        return best_move

    # =========================================================== agent interface

    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "TimmyAgent"
        self.weights = dict(HEURISTIC_WEIGHTS)   # the GA replaces this with its own weights
        self.setup = False
        self.calls = 0                      # how many times step() has been called this game
        self.tt = {}                        # transposition table: position -> (depth, flag, value, move)
        self.history = {}                   # history heuristic: move -> cutoff score
        self.last_depth = 0                 # deepest completed search (for debugging)
        self.game_seen = {}                 # position -> how many times it has occurred this game
        # Optional, set by the GA for fast games; the tournament never sets them:
        # self.time_limit (seconds per move), self.max_depth (depth cap)

    def step(self, board, reserves, player, opponent):
        """Return the Move to play, chosen by iterative-deepening alpha-beta within the time limit."""
        start = time.perf_counter()
        if not self.setup:                  # first call of the game: the board is known now
            self.me, self.opp = player, opponent
            self.precompute(board)
            self.setup = True
        game_ply = 2 * self.calls + player - 1    # plies played so far (README: k-th call)
        self.calls += 1
        self.nodes = 0
        key = state_key(board, reserves, player)                   # position after opponent's move
        self.game_seen[key] = self.game_seen.get(key, 0) + 1
        try:
            move = self.choose_move(board, reserves, game_ply, start)
        except Exception:
            move = None
        if move is None:                    # never return nothing: a strike costs a random move anyway
            move = random_move(board, reserves, player)
        after_b, after_r = copy_state(board, reserves)
        execute_move(after_b, after_r, player, move)
        key = state_key(after_b, after_r, opponent)                # position after our move
        self.game_seen[key] = self.game_seen.get(key, 0) + 1
        return move
