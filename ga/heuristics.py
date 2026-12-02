"""The search space of the GA: which weights it tunes and the range each one may take.

Every key here must match a key of EVAL_WEIGHTS in agents/student_agent.py.
  - A key in BOUNDS but not in EVAL_WEIGHTS is ignored (the GA prints a warning).
  - A key in EVAL_WEIGHTS but not in BOUNDS is held fixed at its value in student_agent.py.
    WIN / LOSS belong there: terminal scores are constants, never tuned.

The range also fixes the sign: a feature that is bad for whoever has it gets a range <= 0,
so the GA never wastes time learning that. Keep every upper bound far below the WIN score.
"""

BOUNDS = {
    # line potential: live lines holding only my top pieces
    "LINE1": (0.0, 10.0),        # 1 of mine
    "LINE2": (0.0, 40.0),        # 2 of mine
    "LINE3": (0.0, 100.0),       # 3 of mine
    # threats
    "THREAT": (0.0, 300.0),      # squares where I complete a line next move
    "FORK": (0.0, 600.0),        # 2+ such squares
    "TEMPO": (0.0, 2000.0),      # side to move has a threat
    # piece safety
    "SECURE": (0.0, 30.0),       # my line pieces the opponent cannot gobble
    "VULNERABLE": (-30.0, 0.0),  # my top pieces the opponent can gobble
    "PIN": (-100.0, 0.0),        # my pieces that would reveal an opponent line if lifted
    "REINFORCED": (0.0, 30.0),       # my top pieces sitting on my own piece
    "BURIED": (0.0, 20.0),      # opponent pieces buried under mine
    # position and material
    "POSITION": (0.0, 5.0),      # live lines through the squares I hold
    "RESERVE_L": (0.0, 30.0),    # larges in reserve
    "RESERVE_M": (0.0, 15.0),    # mediums in reserve
}
