"""Main Genetic Algorithm loop for feature selection.

Wires together the team's modules:
  genetic_selection.initialize_population -> fitness.calc_fitness -> elitism ->
  ga_operators (selection, crossover) -> mutation.bit_flip_mutation -> next generation.

Generation 1 is the random initial population; generation G is the last one evaluated.
The TEST set is never used inside the GA - only by ``test_metrics`` after evolution ends.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Union

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.tree import DecisionTreeClassifier

from fitness import calc_fitness
from ga_operators import (roulette_wheel_selection, single_point_crossover,
                          tournament_selection, two_point_crossover, uniform_crossover)
from genetic_selection import initialize_population
from mutation import bit_flip_mutation, linear_decay_rate

CROSSOVERS = {"single": single_point_crossover, "two": two_point_crossover,
              "uniform": uniform_crossover}
SELECTIONS = ("tournament", "roulette")


@dataclass
class GAParams:
    """All configurable GA settings (defaults = the baseline configuration of the report)."""
    selection: str = "tournament"          # "tournament" | "roulette"
    crossover: str = "uniform"             # "single" | "two" | "uniform"
    mutation: Union[float, str] = 0.05     # a rate in [0,1] or "decay" (0.10 -> 0.01)
    pop_size: int = 20
    generations: int = 25
    crossover_rate: float = 0.8
    elitism: int = 2
    survivor: str = "generational"         # "generational" (+ elitism E) | "mu_plus_lambda"
    tournament_size: int = 3
    alpha: float = 1.0                     # weight of accuracy
    beta: float = 0.01                     # weight of the feature-ratio penalty

    def validate(self) -> None:
        if self.selection not in SELECTIONS:
            raise ValueError(f"selection must be one of {SELECTIONS}")
        if self.crossover not in CROSSOVERS:
            raise ValueError(f"crossover must be one of {tuple(CROSSOVERS)}")
        if self.mutation != "decay":
            self.mutation = float(self.mutation)
            if not 0.0 <= self.mutation <= 1.0:
                raise ValueError("mutation rate must be in [0, 1] or 'decay'")
        if self.pop_size < 2 or self.generations < 1:
            raise ValueError("pop_size must be >= 2 and generations >= 1")
        if self.survivor not in ("generational", "mu_plus_lambda"):
            raise ValueError("survivor must be 'generational' or 'mu_plus_lambda'")
        if not 0 <= self.elitism < self.pop_size:
            raise ValueError("elitism must be in [0, pop_size)")
        if not 1 <= self.tournament_size <= self.pop_size:
            raise ValueError("tournament_size must be in [1, pop_size]")
        if not 0.0 <= self.crossover_rate <= 1.0:
            raise ValueError("crossover_rate must be in [0, 1]")

    def mutation_rate_at(self, generation: int) -> float:
        if self.mutation == "decay":
            return linear_decay_rate(generation, self.generations)
        return float(self.mutation)


def _diversity(population: List[List[int]]) -> float:
    """Mean per-gene standard deviation: 0 = all chromosomes identical, 0.5 = maximum."""
    n, length = len(population), len(population[0])
    total = 0.0
    for j in range(length):
        p = sum(c[j] for c in population) / n
        total += math.sqrt(p * (1 - p))
    return total / length


def run_ga(X_train, y_train, params: GAParams, seed: Optional[int] = None,
           cache: Optional[Dict] = None,
           progress: Optional[Callable[[int, float, float], None]] = None) -> Dict:
    """Run ONE GA run on the training data. Returns best chromosome and per-generation history."""
    params.validate()
    if seed is not None:
        random.seed(seed)
    cache = {} if cache is None else cache  # fitness is deterministic -> safe to memoize

    def score(chrom: List[int]) -> float:
        key = tuple(chrom)
        if key not in cache:
            cache[key] = calc_fitness(chrom, X_train, y_train, params.alpha, params.beta)
        return cache[key]

    def select(pop, fit):
        if params.selection == "tournament":
            return tournament_selection(pop, fit, params.tournament_size)
        return roulette_wheel_selection(pop, fit)

    crossover = CROSSOVERS[params.crossover]
    population = initialize_population(params.pop_size, X_train.shape[1])
    best_hist, avg_hist, div_hist = [], [], []

    for gen in range(params.generations):
        fitness = [score(c) for c in population]
        best_hist.append(max(fitness))
        avg_hist.append(sum(fitness) / len(fitness))
        div_hist.append(_diversity(population))
        if progress:
            progress(gen, best_hist[-1], avg_hist[-1])
        if gen == params.generations - 1:
            break

        rate = params.mutation_rate_at(gen)

        def breed(n_children: int) -> List[List[int]]:
            """Selection -> crossover (with probability crossover_rate) -> mutation."""
            kids: List[List[int]] = []
            while len(kids) < n_children:
                p1, p2 = select(population, fitness), select(population, fitness)
                if random.random() < params.crossover_rate:
                    c1, c2 = crossover(p1, p2)
                else:
                    c1, c2 = p1.copy(), p2.copy()
                kids.append(bit_flip_mutation(c1, rate))      # also repairs empty chromosomes
                if len(kids) < n_children:
                    kids.append(bit_flip_mutation(c2, rate))
            return kids

        if params.survivor == "mu_plus_lambda":
            # (mu + lambda): parents and children compete; the best pop_size of both survive.
            kids = breed(params.pop_size)
            pool = population + kids
            pool_fit = fitness + [score(c) for c in kids]
            order = sorted(range(len(pool)), key=lambda i: pool_fit[i], reverse=True)
            population = [pool[i].copy() for i in order[:params.pop_size]]
        else:
            # Generational replacement + elitism: the best E chromosomes survive unchanged,
            # all other places are taken by new children.
            order = sorted(range(len(population)), key=lambda i: fitness[i], reverse=True)
            next_pop = [population[i].copy() for i in order[:params.elitism]]
            population = next_pop + breed(params.pop_size - len(next_pop))

    best = max(range(len(population)), key=lambda i: fitness[i])
    return {"best_chromosome": population[best], "best_fitness": fitness[best],
            "best_hist": best_hist, "avg_hist": avg_hist, "div_hist": div_hist}


def _cols(X, idx):
    return X.iloc[:, idx] if hasattr(X, "iloc") else X[:, idx]


def test_metrics(chromosome: List[int], X_train, y_train, X_test, y_test) -> Dict[str, float]:
    """Train on the selected features and score ONCE on the held-out test set."""
    idx = [i for i, g in enumerate(chromosome) if g == 1]
    model = DecisionTreeClassifier(random_state=42).fit(_cols(X_train, idx), y_train)
    pred = model.predict(_cols(X_test, idx))
    n = len(chromosome)
    return {"k": len(idx), "reduction_pct": 100.0 * (n - len(idx)) / n,
            "test_acc": accuracy_score(y_test, pred), "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred), "f1": f1_score(y_test, pred)}


def baseline_metrics(X_train, y_train, X_test, y_test) -> Dict[str, float]:
    """Decision Tree on ALL features (the benchmark the GA must beat or match with fewer)."""
    return test_metrics([1] * X_train.shape[1], X_train, y_train, X_test, y_test)


def run_many(X_train, y_train, X_test, y_test, params: GAParams, n_runs: int,
             base_seed: int = 0, cache: Optional[Dict] = None,
             progress: Optional[Callable[[int, int, float, float], None]] = None) -> List[Dict]:
    """Independent runs with seeds base_seed, base_seed+1, ... (reproducible)."""
    names = list(X_train.columns)
    cache = {} if cache is None else cache
    results = []
    for r in range(n_runs):
        cb = (lambda g, b, a, r=r: progress(r, g, b, a)) if progress else None
        res = run_ga(X_train, y_train, params, seed=base_seed + r, cache=cache, progress=cb)
        m = test_metrics(res["best_chromosome"], X_train, y_train, X_test, y_test)
        results.append({"seed": base_seed + r, "best_fitness": res["best_fitness"], **m,
                        "features": [names[i] for i, g in enumerate(res["best_chromosome"]) if g],
                        "best_hist": res["best_hist"], "avg_hist": res["avg_hist"],
                        "div_hist": res["div_hist"]})
    return results
