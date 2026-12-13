import random
import math


def _validate_selection(population, fitness_values):
    if len(population) == 0 or len(population) != len(fitness_values):
        raise ValueError('Population and fitness sizes must match and be nonempty')
    if not all(math.isfinite(f) for f in fitness_values):
        raise ValueError('Fitness must be finite')


def tournament_selection(population, fitness_values, tournament_size=3):
    _validate_selection(population, fitness_values)
    if not 1 <= tournament_size <= len(population):
        raise ValueError('Invalid tournament size')
    competitors = random.sample(range(len(population)), tournament_size)
    winner = max(competitors, key=lambda i: fitness_values[i])
    return population[winner].copy()


def roulette_wheel_selection(population, fitness_values):
    _validate_selection(population, fitness_values)
    weights = [max(0.0, f) for f in fitness_values]
    total_fitness = sum(weights)
    if total_fitness == 0:
        # If no positive fitness exists, select uniformly among the best ties.
        best = max(fitness_values)
        return population[random.choice([i for i, f in enumerate(fitness_values) if f == best])].copy()
    probabilities = [f / total_fitness for f in weights]
    cumulative_sum = 0
    r = random.random()
    for i, probability in enumerate(probabilities):
        cumulative_sum += probability
        if r < cumulative_sum:
            return population[i].copy()
    return population[max(i for i, w in enumerate(weights) if w > 0)].copy()


def _parents(parent1, parent2, minimum):
    if len(parent1) != len(parent2) or len(parent1) < minimum:
        raise ValueError('Invalid parent lengths')
    if any(g not in (0, 1) for p in (parent1, parent2) for g in p):
        raise ValueError('Parents must be binary')
    return list(parent1), list(parent2)


def single_point_crossover(parent1, parent2):
    parent1, parent2 = _parents(parent1, parent2, 2)
    point = random.randint(1, len(parent1) - 1)
    return parent1[:point] + parent2[point:], parent2[:point] + parent1[point:]


def two_point_crossover(parent1, parent2):
    parent1, parent2 = _parents(parent1, parent2, 3)
    point1, point2 = sorted(random.sample(range(1, len(parent1)), 2))
    return (parent1[:point1] + parent2[point1:point2] + parent1[point2:],
            parent2[:point1] + parent1[point1:point2] + parent2[point2:])


def uniform_crossover(parent1, parent2):
    parent1, parent2 = _parents(parent1, parent2, 1)
    child1, child2 = [], []
    for i in range(len(parent1)):
        if random.random() < 0.5:
            child1.append(parent1[i]); child2.append(parent2[i])
        else:
            child1.append(parent2[i]); child2.append(parent1[i])
    return child1, child2
