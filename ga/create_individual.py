"""Making, crossing and mutating individuals. An individual is one dict {weight name: value}."""
import random

from heuristics import BOUNDS


def clip(name, value):
    """Keep `value` inside the range BOUNDS gives for `name`."""
    lo, hi = BOUNDS[name]
    return min(max(value, lo), hi)


def random_individual(base, tunable, rng=random):
    """A copy of `base` with every tunable weight drawn uniformly from its range."""
    ind = dict(base)
    for name in tunable:
        lo, hi = BOUNDS[name]
        ind[name] = rng.uniform(lo, hi)
    return ind


def crossover(a, b, tunable, rng=random):
    """A child of parents a and b. Each tunable weight is either copied from one parent
    (half the time) or a random blend of the two (the other half)."""
    child = dict(a)
    for name in tunable:
        if rng.random() < 0.5:
            child[name] = rng.choice((a[name], b[name]))
        else:
            t = rng.random()
            child[name] = clip(name, t * a[name] + (1 - t) * b[name])
    return child


def mutate(a, tunable, rng=random, rate=0.25, scale=0.15):
    """A copy of `a` where each tunable weight, with probability `rate`, gets Gaussian noise
    of standard deviation `scale` x (width of its range), clipped back into range."""
    out = dict(a)
    for name in tunable:
        if rng.random() < rate:
            lo, hi = BOUNDS[name]
            out[name] = clip(name, out[name] + rng.gauss(0.0, scale * (hi - lo)))
    return out
