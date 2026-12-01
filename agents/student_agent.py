"""Goblet Gobblers agent: negamax (a variant of minimax) alpha-beta with iterative deepening.

Board = 6 bitboards [P1 S, M, L, P2 S, M, L], one bit per cell (row * 4 + col).
Move = int ((src + 1) << 6) | (dst << 2) | size, src = -1 for a placement.
"""
from agents.agent import Agent
from store import register_agent
from helpers import Move, LINES, check_move_validity, get_valid_moves
import constants
import time

# Constants
TIME_BUDGET = 1.5          # seconds per move (limit 2.0)
CHECK_EVERY = 511          # clock check every 512 nodes
MAX_SEARCH_DEPTH = 64      # depth cap
WIN = 1_000_000            # win score (minus distance)
WIN_THRESHOLD = WIN - 1000 # above this = forced win
INF = 10 * WIN
TT_MAX_ENTRIES = 400_000   # TT size cap (memory)
TT_EXACT, TT_LOWER, TT_UPPER = 0, 1, 2

FULL = 0xFFFF


class _OutOfTime(Exception):
    """Time budget used up."""


# Bitboard state
def to_bitboards(board, reserves):
    """numpy board/reserves -> (bb, res, obstacle mask)."""
    bb = [0, 0, 0, 0, 0, 0]
    obs = 0
    cells = board.tolist()                # lists are faster than numpy here
    for r in range(4):
        row = cells[r]
        for c in range(4):
            bit = 1 << (r * 4 + c)
            stack = row[c]
            for s in range(3):
                v = stack[s]              # 0 empty, 1 / 2 player, 3 obstacle
                if v == 1:
                    bb[s] |= bit
                elif v == 2:
                    bb[3 + s] |= bit
                elif v == 3:
                    obs |= bit
    rs = reserves.tolist()                # rows 1, 2 = players
    res = [rs[1][0], rs[1][1], rs[1][2], rs[2][0], rs[2][1], rs[2][2]]
    return bb, res, obs


def winning_masks(win_length, obs):
    """Masks of winning lines that avoid the obstacle."""
    masks = []
    for line in LINES[win_length]:
        m = 0
        for (r, c) in line:
            m |= 1 << (r * 4 + c)
        if not m & obs:
            masks.append(m)
    return masks


def top_masks(bb):
    """Cells topped by player 1 / player 2."""
    s1, m1, l1, s2, m2, l2 = bb
    any_l = l1 | l2                       # cells holding a large
    any_ml = m1 | m2 | any_l              # cells holding a medium or large
    top1 = l1 | (m1 & ~any_l) | (s1 & ~any_ml)
    top2 = l2 | (m2 & ~any_l) | (s2 & ~any_ml)
    return top1, top2


def winner_after(bb, mover, lines):
    """Winner after `mover` moved (0 = none); opponent checked first (uncovering rule)."""
    top1, top2 = top_masks(bb)
    if mover == 1:
        mine, theirs = top1, top2
    else:
        mine, theirs = top2, top1
    for m in lines:                       # all cells of the line set
        if theirs & m == m:
            return 3 - mover
    for m in lines:
        if mine & m == m:
            return mover
    return 0


def generate_moves(bb, res, obs, player, allow_moves):
    """Legal moves of `player`."""
    s1, m1, l1, s2, m2, l2 = bb
    any_l = l1 | l2
    any_ml = m1 | m2 | any_l
    any_piece = s1 | s2 | any_ml
    free = FULL & ~obs
    dest = (free & ~any_piece, free & ~any_ml, free & ~any_l)   # targets per size
    k = 0 if player == 1 else 3
    moves = []
    # Placements.
    for s in (0, 1, 2):
        if res[k + s]:
            d = dest[s]
            while d:                      # each set bit
                low = d & -d              # lowest set bit
                d ^= low
                moves.append(((low.bit_length() - 1) << 2) | s)
    if allow_moves:
        # Board moves (own top pieces).
        own_top = (bb[k] & ~any_ml, bb[k + 1] & ~any_l, bb[k + 2])
        for s in (0, 1, 2):
            src = own_top[s]
            while src:
                sbit = src & -src
                src ^= sbit
                src_code = sbit.bit_length() << 6        # (src + 1) << 6
                d = dest[s] & ~sbit
                while d:
                    low = d & -d
                    d ^= low
                    moves.append(src_code | ((low.bit_length() - 1) << 2) | s)
    return moves


def apply_move(bb, res, player, mv):
    """Play `mv` in place."""
    s = mv & 3                            # unpack
    dst = (mv >> 2) & 15
    src = (mv >> 6) - 1
    k = (0 if player == 1 else 3) + s     # bb / res index
    if src < 0:                           # placement
        res[k] -= 1
    else:
        bb[k] &= ~(1 << src)
    bb[k] |= 1 << dst


def undo_move(bb, res, player, mv):
    """Take back `mv`."""
    s = mv & 3
    dst = (mv >> 2) & 15
    src = (mv >> 6) - 1
    k = (0 if player == 1 else 3) + s
    bb[k] &= ~(1 << dst)
    if src < 0:
        res[k] += 1
    else:
        bb[k] |= 1 << src


def decode_move(mv):
    """int -> helpers.Move."""
    s = mv & 3
    dst = (mv >> 2) & 15
    src = (mv >> 6) - 1
    return Move(None if src < 0 else divmod(src, 4), divmod(dst, 4), s)


def position_key(bb, res, player):
    """Unique int key: bitboards, reserves, side to move."""
    key = bb[0] | (bb[1] << 16) | (bb[2] << 32) | (bb[3] << 48) | (bb[4] << 64) | (bb[5] << 80)
    key |= (res[0] | (res[1] << 2) | (res[2] << 4) | (res[3] << 6) | (res[4] << 8) | (res[5] << 10)) << 96
    return (key << 1) | (player - 1)


# Evaluation (placeholder). Score is for `player`, the side to move;
# keep it fast and far below WIN_THRESHOLD.
LINE_WEIGHTS_TO_MOVE = (0, 1, 4, 40, 0)     # by own pieces in an open line
LINE_WEIGHTS_WAITING = (0, 1, 4, 15, 0)     # opponent's lines
LARGE_IN_RESERVE = 2                        # per large in reserve


def evaluate(bb, res, player, lines):
    """Open lines by piece count, plus large pieces in reserve."""
    top1, top2 = top_masks(bb)
    if player == 1:
        mine, theirs, k_me, k_opp = top1, top2, 0, 3
    else:
        mine, theirs, k_me, k_opp = top2, top1, 3, 0
    score = 0
    for m in lines:
        a = mine & m
        b = theirs & m
        if a:                             # mixed lines are dead
            if not b:
                score += LINE_WEIGHTS_TO_MOVE[a.bit_count()]
        elif b:
            score -= LINE_WEIGHTS_WAITING[b.bit_count()]
    score += LARGE_IN_RESERVE * (res[k_me + 2] - res[k_opp + 2])
    return score


# Agent
@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self.calls = 0                    # turns played, for the ply
        self.tt = {}                      # key -> (depth, flag, value, move)
        self.history = [0] * (2 * 2048)   # history heuristic
        self.stats = []                   # (ply, depth, nodes, time, score)
        self.killers = [[None, None] for _ in range(MAX_SEARCH_DEPTH + 2)]   # 2 per depth

    def step(self, board, reserves, player, opponent):
        """Search the position and return a legal Move."""
        start = time.perf_counter()
        self.deadline = start + TIME_BUDGET
        self.allow_moves = constants.ALLOW_MOVES
        self.max_plies = constants.MAX_PLIES
        bb, res, obs = to_bitboards(board, reserves)
        self.obs = obs
        self.lines = winning_masks(constants.WIN_LENGTH, obs)
        # Our k-th call is ply 2k (P1) or 2k + 1 (P2).
        root_ply = 2 * self.calls + (player - 1)
        self.calls += 1
        if len(self.tt) > TT_MAX_ENTRIES:
            self.tt.clear()
        self.history = [h >> 2 for h in self.history]   # age history
        for k in self.killers:                          # reset killers
            k[0] = k[1] = None
        self.nodes = 0

        best_mv = None
        try:                                            # a crash must not cost a strike
            best_mv, depth, score = self.iterative_deepening(bb, res, player, root_ply)
        except Exception:
            best_mv = None
            depth, score = 0, 0

        move = decode_move(best_mv) if best_mv is not None else None
        # Safety net: fall back to a legal move.
        if move is None or not check_move_validity(board, reserves, player, move, self.allow_moves):
            legal = get_valid_moves(board, reserves, player, self.allow_moves)
            move = legal[0] if legal else None

        elapsed = time.perf_counter() - start
        self.stats.append((root_ply, depth, self.nodes, round(elapsed, 3), score))
        return move

    def iterative_deepening(self, bb, res, player, root_ply):
        """Depth 1, 2, 3, ... until time runs out; keep the last completed result."""
        moves = generate_moves(bb, res, self.obs, player, self.allow_moves)
        if not moves:
            return None, 0, -WIN
        best_mv, best_score, completed = moves[0], 0, 0
        max_depth = min(MAX_SEARCH_DEPTH, self.max_plies - root_ply)
        for depth in range(1, max_depth + 1):
            try:
                score, mv = self.search_root(bb, res, player, depth, moves, root_ply)
            except _OutOfTime:
                break
            best_mv, best_score, completed = mv, score, depth
            moves.remove(mv)                 # best move first next time
            moves.insert(0, mv)
            if abs(score) >= WIN_THRESHOLD:  # forced result found
                break
        return best_mv, completed, best_score

    def search_root(self, bb, res, player, depth, moves, root_ply):
        """Best (score, move) at the root."""
        alpha, beta = -INF, INF
        best_score, best_mv = -INF, moves[0]
        for mv in moves:
            score = self.score_move(bb, res, player, mv, depth, alpha, beta, root_ply, 0)
            if score > best_score:
                best_score, best_mv = score, mv
                if score > alpha:
                    alpha = score
        return best_score, best_mv

    def score_move(self, bb, res, player, mv, depth, alpha, beta, ply, dist):
        """Value of `mv` for `player`; `dist` = plies from root."""
        apply_move(bb, res, player, mv)
        w = winner_after(bb, player, self.lines)
        if w == player:
            value = WIN - dist                 # faster wins score higher
        elif w:
            value = -(WIN - dist)              # uncovered opponent line
        elif ply + 1 >= self.max_plies:
            value = 0                          # ply-cap draw
        else:
            value = -self.negamax(bb, res, 3 - player, depth - 1, -beta, -alpha, ply + 1, dist + 1)
        undo_move(bb, res, player, mv)
        return value

    def negamax(self, bb, res, player, depth, alpha, beta, ply, dist):
        """Alpha-beta in negamax form (minimax variant for zero-sum games); 
            value for `player` (side to move)."""
        self.nodes += 1
        if not (self.nodes & CHECK_EVERY) and time.perf_counter() > self.deadline:
            raise _OutOfTime
        if depth == 0:                         # leaf: evaluate
            return evaluate(bb, res, player, self.lines)

        # Transposition table (off near the ply cap, where values depend on ply).
        use_tt = ply + depth < self.max_plies
        tt_move = None
        key = 0
        if use_tt:
            key = position_key(bb, res, player)
            entry = self.tt.get(key)
            if entry is not None:
                e_depth, e_flag, e_value, tt_move = entry
                if e_depth >= depth:
                    # win scores are stored relative to this node
                    if e_value >= WIN_THRESHOLD:
                        e_value -= dist
                    elif e_value <= -WIN_THRESHOLD:
                        e_value += dist
                    if e_flag == TT_EXACT:
                        return e_value
                    if e_flag == TT_LOWER:
                        if e_value >= beta:
                            return e_value
                    elif e_value <= alpha:
                        return e_value

        moves = generate_moves(bb, res, self.obs, player, self.allow_moves)
        if not moves:
            if self.allow_moves:
                return -(WIN - dist)           # no moves: loss
            # moves off: pass, or draw if both are stuck
            if not generate_moves(bb, res, self.obs, 3 - player, False):
                return 0
            return -self.negamax(bb, res, 3 - player, depth - 1, -beta, -alpha, ply + 1, dist + 1)

        # Ordering: TT move, killers, then history.
        hist = self.history
        base = (player - 1) * 2048
        moves.sort(key=lambda m: hist[base + m], reverse=True)
        killers = self.killers[dist] if dist < len(self.killers) else ()
        for km in killers:
            if km is not None and km in moves:
                moves.remove(km)
                moves.insert(0, km)
        if tt_move is not None and tt_move in moves:
            moves.remove(tt_move)
            moves.insert(0, tt_move)

        alpha_orig = alpha
        best, best_mv = -INF, moves[0]
        for mv in moves:
            value = self.score_move(bb, res, player, mv, depth, alpha, beta, ply, dist)
            if value > best:
                best, best_mv = value, mv
                if value > alpha:
                    alpha = value
                    if alpha >= beta:
                        # cutoff: reward this move
                        hist[base + mv] += depth * depth
                        if dist < len(self.killers):
                            k = self.killers[dist]
                            if k[0] != mv:
                                k[1] = k[0]
                                k[0] = mv
                        break

        if use_tt:
            if best <= alpha_orig:
                flag = TT_UPPER
            elif best >= beta:
                flag = TT_LOWER
            else:
                flag = TT_EXACT
            stored = best
            if stored >= WIN_THRESHOLD:
                stored += dist
            elif stored <= -WIN_THRESHOLD:
                stored -= dist
            self.tt[key] = (depth, flag, stored, best_mv)
        return best
