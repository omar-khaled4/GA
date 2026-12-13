import random


def create_chromosome(n_features):
    if n_features < 1:
        raise ValueError('n_features must be positive')
    chromosome = [random.randint(0, 1) for _ in range(n_features)]
    if sum(chromosome) == 0:
        chromosome[random.randrange(n_features)] = 1
    return chromosome


def initialize_population(pop_size, n_features):
    if pop_size < 1 or n_features < 1:
        raise ValueError('Population and feature counts must be positive')
    population = [[1] * n_features]
    while len(population) < pop_size:
        population.append(create_chromosome(n_features))
    return population


def selected_names(chromosome, feature_names):
    return [name for gene, name in zip(chromosome, feature_names) if gene == 1]
