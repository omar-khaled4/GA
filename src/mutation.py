"""Mutation operators (Person 5).

Chromosomes are plain Python lists of 0/1 genes (1 = feature selected), exactly like the
rest of the team's code, so every operator can be chained: selection -> crossover -> mutation.
"""
from __future__ import annotations

import random
from typing import List, Sequence


def bit_flip_mutation(chromosome: Sequence[int], rate: float, rng=random) -> List[int]:
    """Flip each gene independently with probability ``rate``.

    Returns a NEW list (the input is not modified). If every gene ends up 0 the child is
    invalid (no feature to train on), so one random gene is switched on ("repair").
    ``rng`` is the ``random`` module by default, or any ``random.Random`` instance.
    """
    if not 0.0 <= rate <= 1.0:
        raise ValueError("mutation rate must be in [0, 1]")
    if len(chromosome) == 0:
        raise ValueError("chromosome must not be empty")
    child = [1 - g if rng.random() < rate else g for g in chromosome]
    if sum(child) == 0:
        child[rng.randrange(len(child))] = 1
    return child


def linear_decay_rate(generation: int, n_generations: int,
                      start: float = 0.10, end: float = 0.01) -> float:
    """Adaptive schedule: high rate early (explore), low rate late (refine)."""
    if n_generations <= 1:
        return start
    return start + (end - start) * generation / (n_generations - 1)
