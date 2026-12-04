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


# Evaluation: Timmy's features and GA-tuned weights, computed on bitboards.
# Score is for `player`, the side to move; keep it fast and far below WIN_THRESHOLD.
WEIGHTS = {
    "LINE1": 0.152, "LINE2": 15.743, "LINE3": 21.936,
    "THREAT": 229.611, "FORK": 236.336, "TEMPO": 1133.164,
    "SECURE": 4.987, "VULNERABLE": -15.871, "PIN": -50.073,
    "REINFORCED": 14.907, "BURIED": 16.042, "POSITION": 4.831,
    "RESERVE_L": 26.829, "RESERVE_M": 15.0,
}
CONTEMPT = 50.0          # a draw counts as -CONTEMPT for us, so we play on when ahead
FEATURES = ("LINE1", "LINE2", "LINE3", "THREAT", "FORK", "SECURE", "VULNERABLE", "PIN",
            "REINFORCED", "BURIED", "POSITION", "RESERVE_L", "RESERVE_M")


def _max_size(mask, top_s, top_m, top_l):
    """Largest top-piece size among the cells of mask (-1 if none)."""
    if mask & top_l:
        return 2
    if mask & top_m:
        return 1
    if mask & top_s:
        return 0
    return -1


def _largest_reserve(res, k):
    for s in (2, 1, 0):
        if res[k + s]:
            return s
    return -1


def _features(p, bb, res, ctx, top_p, top_q, top_s, top_m, top_l):
    """Feature counts for player p, plus the number of squares where p wins next move."""
    k, kq = (0, 3) if p == 1 else (3, 0)
    sp, mp, lp, sq, mq, lq = bb[k], bb[k + 1], bb[k + 2], bb[kq], bb[kq + 1], bb[kq + 2]
    any_m = mp | mq
    # Piece directly under each of p's top pieces: p's own (reinforced) or q's.
    reinforced = (top_p & top_l & (mp | (sp & ~any_m))) | (top_p & top_m & sp)
    below_q = (top_p & top_l & (mq | (sq & ~any_m))) | (top_p & top_m & sq)
    reserve_p = _largest_reserve(res, k)
    q_cover = max(_largest_reserve(res, kq), _max_size(top_q, top_s, top_m, top_l))
    if q_cover <= 0:
        big_enough = FULL
    elif q_cover == 1:
        big_enough = top_m | top_l
    else:
        big_enough = top_l
    line_cnt = [0, 0, 0, 0]
    secure = 0
    win_squares = 0
    for m in ctx.lines:
        mine = top_p & m
        if not mine:
            continue
        n = mine.bit_count()
        if not top_q & m:
            line_cnt[n] += 1
            if n >= 2:
                secure += (mine & big_enough).bit_count()
        if n == 3:
            empty = m & ~mine
            top = _max_size(empty, top_s, top_m, top_l)
            best = max(reserve_p, _max_size((top_p & ~mine) | (mine & reinforced), top_s, top_m, top_l))
            if best > top:
                win_squares |= empty
    threats = win_squares.bit_count()
    vulnerable = (top_p & ~big_enough).bit_count()
    buried = ((top_p & top_l & sq).bit_count() + (top_p & top_l & mq).bit_count()
              + (top_p & top_m & sq).bit_count())
    position = 0
    pin = 0
    cells = top_p
    while cells:
        bit = cells & -cells
        cells ^= bit
        i = bit.bit_length() - 1
        position += ctx.viability[i]
        if bit & below_q:
            for m in ctx.lines_through[i]:
                rest = m & ~bit
                if top_q & rest == rest:
                    pin += 1
                    break
    return (line_cnt[1], line_cnt[2], line_cnt[3], threats, 1 if threats >= 2 else 0, secure,
            vulnerable, pin, reinforced.bit_count(), buried, position, res[k + 2], res[k + 1]), threats


def evaluate(bb, res, player, ctx):
    s1, m1, l1, s2, m2, l2 = bb
    top_l = l1 | l2
    any_ml = m1 | m2 | top_l
    top_m = any_ml & ~top_l
    top_s = (s1 | s2) & ~any_ml
    top1, top2 = top_masks(bb)
    if player == 1:
        tp, tq = top1, top2
    else:
        tp, tq = top2, top1
    fp, threats_p = _features(player, bb, res, ctx, tp, tq, top_s, top_m, top_l)
    fq, _ = _features(3 - player, bb, res, ctx, tq, tp, top_s, top_m, top_l)
    score = 0.0
    for w, a, b in zip(ctx.w, fp, fq):
        score += w * (a - b)
    if threats_p:
        score += ctx.tempo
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
        self.game_seen = {}               # position -> times seen this game
        self.w = tuple(WEIGHTS[f] for f in FEATURES)   # eval weights, in FEATURES order
        self.tempo = WEIGHTS["TEMPO"]

    def step(self, board, reserves, player, opponent):
        """Search the position and return a legal Move."""
        start = time.perf_counter()
        self.deadline = start + TIME_BUDGET
        self.allow_moves = constants.ALLOW_MOVES
        self.max_plies = constants.MAX_PLIES
        bb, res, obs = to_bitboards(board, reserves)
        self.obs = obs
        self.lines = winning_masks(constants.WIN_LENGTH, obs)
        self.lines_through = [[m for m in self.lines if m >> i & 1] for i in range(16)]
        self.viability = [len(ls) for ls in self.lines_through]
        self.me = player
        key = position_key(bb, res, player)                  # repetition count for this game
        self.game_seen[key] = self.game_seen.get(key, 0) + 1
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
            # A timeout can interrupt an undo. Keep the root position for repetition tracking.
            best_mv, depth, score = self.iterative_deepening(bb.copy(), res.copy(), player, root_ply)
        except Exception:
            best_mv = None
            depth, score = 0, 0

        move = decode_move(best_mv) if best_mv is not None else None
        # Safety net: fall back to a legal move.
        if move is None or not check_move_validity(board, reserves, player, move, self.allow_moves):
            legal = get_valid_moves(board, reserves, player, self.allow_moves)
            move = legal[0] if legal else None

        if best_mv is not None:                         # record the position after our move
            apply_move(bb, res, player, best_mv)
            key = position_key(bb, res, 3 - player)
            self.game_seen[key] = self.game_seen.get(key, 0) + 1
            undo_move(bb, res, player, best_mv)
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
            if abs(score) < WIN_THRESHOLD:     # repeating a position makes no progress
                apply_move(bb, res, player, mv)
                score -= CONTEMPT * self.game_seen.get(position_key(bb, res, 3 - player), 0)
                undo_move(bb, res, player, mv)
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
            value = -CONTEMPT if player == self.me else CONTEMPT   # ply-cap draw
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
            return evaluate(bb, res, player, self)

        # Transposition table (off near the ply cap, where values depend on ply).
        remaining = self.max_plies - ply
        use_tt = depth < remaining
        tt_move = None
        key = 0
        if use_tt:
            key = position_key(bb, res, player)
            entry = self.tt.get(key)
            if entry is not None:
                e_depth, e_flag, e_value, tt_move = entry
                # A cached score may come from a deeper search than this call requests.
                if depth <= e_depth < remaining and (
                    abs(e_value) < WIN_THRESHOLD or WIN - abs(e_value) < remaining
                ):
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
                return -CONTEMPT if player == self.me else CONTEMPT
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
