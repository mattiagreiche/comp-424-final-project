# GA weight tuning

Tunes the eval weights of `agents/student_agent.py` by playing games. Nothing here is submitted:
only the final weights get pasted into `EVAL_WEIGHTS` in `student_agent.py`.

| File | What it does |
|---|---|
| `heuristics.py` | `BOUNDS`: which weights are tuned and the range of each. Keys must match `EVAL_WEIGHTS`. |
| `create_individual.py` | Random individuals, crossover and mutation. |
| `play.py` | A fast game loop (no simulator), with strikes like the referee. |
| `run_ga.py` | The GA itself. Saves everything to `results.json` after every generation. |

## What student_agent.py must do for the GA to work

1. Have a module-level dict `EVAL_WEIGHTS` whose keys match `BOUNDS` (keys not in `BOUNDS`, like
   `WIN` / `LOSS`, stay fixed).
2. In `__init__`: `self.weights = dict(EVAL_WEIGHTS)`, and the eval reads **`self.weights[...]`**,
   not `EVAL_WEIGHTS[...]` (two agents with different weights play each other in one process).
3. The search uses `getattr(self, "time_limit", STEP_TIME_LIMIT - 0.2)` as its per-move budget,
   and optionally `getattr(self, "max_depth", None)` as a depth cap. The GA sets small values so
   games are fast; the tournament never sets them, so the defaults apply there.
4. `__init__` must not use `board` (it does not exist there): do the obstacle setup on the first
   `step()` call.

## Running (from the project folder, venv active)

```
python ga/run_ga.py                         # 16 individuals, 15 generations, vs greedy + champion
python ga/run_ga.py --pop 24 --gens 30 --seeds 6 --time-limit 0.2
python ga/run_ga.py --resume --gens 10      # continue a stopped run
python ga/run_ga.py --check 50              # best weights vs your current EVAL_WEIGHTS, 100 games
python ga/run_ga.py -h                      # every option
```

Cost: pop x opponents x seeds x 2 games per generation. Defaults: 16 x 2 x 4 x 2 = 256 games,
split across worker processes (`--workers`, default: half your cores, at most 6, at low
priority so the computer stays usable). Start small to check speed, then scale up.

Tips: fitness is noisy with few games, so trust `--check` with many seeds before adopting new
weights. If `strikes` is not 0, your agent made illegal moves or crashed - fix that first.
