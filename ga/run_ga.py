"""Genetic algorithm that tunes the eval weights of agents/student_agent.py.

Run from the project folder (with your venv active):
    python ga/run_ga.py                                  # defaults: 16 individuals, 15 generations
    python ga/run_ga.py --pop 24 --gens 30 --seeds 6     # bigger, slower, less noisy
    python ga/run_ga.py --resume                         # continue from ga/results.json
    python ga/run_ga.py --check 50                       # best weights vs your current EVAL_WEIGHTS

Each generation:
  1. Every individual plays paired games (same seed, both seats) on fresh seeds against each
     opponent in --opponents: 'greedy', 'random', and/or 'champion' (last generation's best).
     All individuals get the same seeds, so they are compared on the same boards.
  2. Fitness = average points (win 1, draw 0.5, loss 0).
  3. The top --elite individuals survive unchanged; the rest are children of parents picked by
     tournament selection, then crossover, then mutation.
Everything is saved to ga/results.json after every generation, and the best weights are
printed at the end, ready to paste into your weights dict (HEURISTIC_WEIGHTS or EVAL_WEIGHTS).
"""
import argparse
import json
import os
import random
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for path in (HERE, ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

from heuristics import BOUNDS                                        # noqa: E402
from create_individual import random_individual, crossover, mutate  # noqa: E402
from play import play_match, load_class                             # noqa: E402
import importlib                                                     # noqa: E402


# Half the logical cores, at most 6: leaves the machine responsive while the GA runs.
DEFAULT_WORKERS = max(1, min(6, (os.cpu_count() or 2) // 2))


def low_priority():
    """Run in each worker process: drop its CPU priority so the desktop stays responsive.
    Windows: BELOW_NORMAL priority class. Linux / macOS: nice +10."""
    try:
        if os.name == "nt":
            import ctypes
            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
        else:
            os.nice(10)
    except Exception:
        pass                                     # priority is a nicety, never a reason to stop


def make_pool(workers):
    """Worker processes at low priority, each replaced after 20 games to keep memory flat."""
    return Pool(workers, initializer=low_priority, maxtasksperchild=20)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pop", type=int, default=16, help="individuals per generation")
    ap.add_argument("--gens", type=int, default=15, help="generations to run")
    ap.add_argument("--seeds", type=int, default=4, help="board seeds per opponent (x2 games: both seats)")
    ap.add_argument("--opponents", default="greedy,champion", help="comma list: greedy, random, champion")
    ap.add_argument("--elite", type=int, default=2, help="best individuals copied unchanged")
    ap.add_argument("--tournament", type=int, default=3, help="tournament size for parent selection")
    ap.add_argument("--mut-rate", type=float, default=0.25, help="chance each weight is mutated")
    ap.add_argument("--mut-scale", type=float, default=0.15, help="mutation size, as a fraction of the range")
    ap.add_argument("--time-limit", type=float, default=0.1, help="seconds per move given to the agent")
    ap.add_argument("--max-depth", type=int, default=None, help="optional search depth cap")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                    help=f"parallel game processes (default {DEFAULT_WORKERS}: half your cores, at most 6)")
    ap.add_argument("--agent", default="agents.student_agent:StudentAgent", help="module:Class to tune")
    ap.add_argument("--results", default=os.path.join(HERE, "results.json"))
    ap.add_argument("--resume", action="store_true", help="continue from the last generation in --results")
    ap.add_argument("--check", type=int, default=0, help="only compare best vs current weights on N seeds")
    ap.add_argument("--rng-seed", type=int, default=None, help="seed of the GA itself, for repeatable runs")
    return ap.parse_args()


def base_weights(agent_spec):
    """EVAL_WEIGHTS of the agent's module, and the names the GA can tune."""
    module = importlib.import_module(agent_spec.split(":")[0])
    load_class(agent_spec)                       # fail early if the class is missing
    names = [n for n in ("HEURISTIC_WEIGHTS", "EVAL_WEIGHTS") if hasattr(module, n)]
    if not names:
        sys.exit(f"{agent_spec}: no HEURISTIC_WEIGHTS or EVAL_WEIGHTS dict found in the module.")
    base = dict(getattr(module, names[0]))
    tunable = [k for k in BOUNDS if k in base]
    missing = [k for k in BOUNDS if k not in base]
    fixed = [k for k in base if k not in BOUNDS]
    if missing:
        print(f"WARNING: in heuristics.BOUNDS but not in EVAL_WEIGHTS (ignored): {missing}")
    if fixed:
        print(f"Held fixed (not in BOUNDS): {fixed}")
    if not tunable:
        sys.exit("No weight to tune: the keys of BOUNDS and EVAL_WEIGHTS do not overlap.")
    print(f"Tuning {len(tunable)} weights: {tunable}")
    return base, tunable


def load_results(path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path) as fh:
            return json.load(fh)
    return None


def save_results(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(data, fh, indent=1)
    os.replace(tmp, path)                        # never leaves a half-written file


def evaluate_population(pop, opponents, champion, seeds, cfg, pool):
    """Fitness of every individual: average points over all its games."""
    jobs = []
    for i, ind in enumerate(pop):
        for opp in opponents:
            for seed in seeds:
                for seat in (1, 2):
                    jobs.append((i, ind, opp, champion, seed, seat, cfg))
    points = [0.0] * len(pop)
    games = [0] * len(pop)
    slowest, strikes = 0.0, 0
    for i, pts, info in pool.imap_unordered(play_match, jobs, chunksize=1):
        points[i] += pts
        games[i] += 1
        slowest = max(slowest, info["slowest"])
        strikes += info["strikes"]
    return [p / g for p, g in zip(points, games)], slowest, strikes, len(jobs)


def select(pop, fitness, k, rng):
    """Tournament selection: the fittest of k random individuals."""
    picks = rng.sample(range(len(pop)), min(k, len(pop)))
    return pop[max(picks, key=lambda i: fitness[i])]


def rounded(ind):
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in ind.items()}


def run_check(args, base, results, cfg):
    """Play the best weights found against the current EVAL_WEIGHTS, both seats, N seeds."""
    if not results or "best_weights" not in results:
        sys.exit("No results yet: run the GA first.")
    best = results["best_weights"]
    rng = random.Random(args.rng_seed)
    seeds = [rng.randrange(10**6) for _ in range(args.check)]
    jobs = [(0, best, "champion", base, s, seat, cfg) for s in seeds for seat in (1, 2)]
    with make_pool(args.workers) as pool:
        pts = [p for _, p, _ in pool.imap_unordered(play_match, jobs)]
    print(f"Best GA weights vs current EVAL_WEIGHTS: {sum(pts)}/{len(pts)} points "
          f"({100 * sum(pts) / len(pts):.1f}%). Above 50% means the GA weights are stronger.")


def main():
    args = parse_args()
    rng = random.Random(args.rng_seed)
    base, tunable = base_weights(args.agent)
    cfg = {"agent": args.agent, "time_limit": args.time_limit, "max_depth": args.max_depth}
    opponents = [o.strip() for o in args.opponents.split(",") if o.strip()]
    results = load_results(args.results)

    if args.check:
        return run_check(args, base, results, cfg)

    if args.resume and results and results.get("generations"):
        last = results["generations"][-1]
        pop = [dict(base, **ind["weights"]) for ind in last["population"]]
        champion = dict(base, **last["best_weights"])
        start_gen = last["gen"] + 1
        print(f"Resuming from generation {last['gen']} in {args.results}")
    else:
        # Generation 0: your current weights, plus random individuals.
        pop = [dict(base)] + [random_individual(base, tunable, rng) for _ in range(args.pop - 1)]
        champion = dict(base)
        start_gen = 0
        results = {"config": vars(args), "tunable": tunable, "base_weights": base, "generations": []}

    print(f"Using {args.workers} worker processes (change with --workers).")
    with make_pool(args.workers) as pool:
        for gen in range(start_gen, start_gen + args.gens):
            t0 = time.time()
            seeds = [rng.randrange(10**6) for _ in range(args.seeds)]
            fitness, slowest, strikes, n_games = evaluate_population(pop, opponents, champion, seeds, cfg, pool)
            order = sorted(range(len(pop)), key=lambda i: fitness[i], reverse=True)
            best = pop[order[0]]
            mean = sum(fitness) / len(fitness)
            print(f"gen {gen:3d}  best {fitness[order[0]]:.3f}  mean {mean:.3f}  "
                  f"games {n_games}  slowest move {slowest:.2f}s  strikes {strikes}  "
                  f"({time.time() - t0:.0f}s)")
            if strikes:
                print("         WARNING: strikes mean illegal moves or exceptions in your agent.")

            results["generations"].append({
                "gen": gen, "best_fitness": fitness[order[0]], "mean_fitness": mean,
                "seeds": seeds, "slowest_move": slowest, "strikes": strikes,
                "best_weights": rounded({k: best[k] for k in tunable}),
                "population": [{"fitness": fitness[i], "weights": rounded({k: pop[i][k] for k in tunable})}
                               for i in order],
            })
            results["best_weights"] = rounded(best)
            save_results(args.results, results)

            # Next generation: elites, then children.
            champion = dict(best)
            nxt = [dict(pop[i]) for i in order[:args.elite]]
            while len(nxt) < args.pop:
                a = select(pop, fitness, args.tournament, rng)
                b = select(pop, fitness, args.tournament, rng)
                child = crossover(a, b, tunable, rng)
                nxt.append(mutate(child, tunable, rng, args.mut_rate, args.mut_scale))
            pop = nxt

    print("\nBest weights (paste into your weights dict):")
    print("HEURISTIC_WEIGHTS = {")
    for k, v in results["best_weights"].items():
        print(f"    {k!r}: {v},")
    print("}")
    print(f"\nThen check it: python ga/run_ga.py --check 50")


if __name__ == "__main__":
    main()
