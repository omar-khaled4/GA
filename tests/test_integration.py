import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
import random
import pandas as pd
from sklearn.model_selection import train_test_split
from genetic_selection import initialize_population
from fitness import calc_fitness
from ga_operators import *


def main():
    random.seed(42)
    data = pd.read_csv(Path(__file__).resolve().parent.parent / 'data' / 'breast_cancer_dataset.csv')
    X, y = data.drop(columns='target'), data['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
    population = initialize_population(10, X_train.shape[1])
    scores = [calc_fitness(chrom, X_train, y_train) for chrom in population]
    print(f'Train: {len(X_train)}, reserved test: {len(X_test)}, features: {X_train.shape[1]}')
    print(f'Initial population fitness range: {min(scores):.4f}–{max(scores):.4f}')
    for select in (tournament_selection, roulette_wheel_selection):
        for cross in (single_point_crossover, two_point_crossover, uniform_crossover):
            p1, p2 = select(population, scores), select(population, scores)
            before = (p1.copy(), p2.copy())
            c1, c2 = cross(p1, p2)
            assert (p1, p2) == before
            assert len(c1) == len(c2) == 30
            assert all(sorted((a,b)) == sorted((c,d)) for a,b,c,d in zip(p1,p2,c1,c2))
            child_scores = [calc_fitness(c, X_train, y_train) for c in (c1,c2)]
            print(f'{select.__name__} + {cross.__name__}: PASS, child fitness {child_scores[0]:.4f}, {child_scores[1]:.4f}')
    assert calc_fitness([0]*30, X_train, y_train) == -1.0
    assert roulette_wheel_selection([[0],[1]], [-1, .5]) == [1]
    assert roulette_wheel_selection([[0],[1]], [0,0]) in ([0],[1])
    assert roulette_wheel_selection([[0],[1]], [-1,-.5]) == [1]
    print('Edge cases: PASS. Test set not evaluated.')

if __name__ == '__main__':
    main()
