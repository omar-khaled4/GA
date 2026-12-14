"""Unit tests for mutation and a tiny end-to-end GA smoke test. Run: python -m unittest discover tests"""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ga import GAParams, run_ga  # noqa: E402
from mutation import bit_flip_mutation, linear_decay_rate  # noqa: E402
from source_code import get_prepared_data  # noqa: E402


class TestMutation(unittest.TestCase):
    def test_rate_zero_keeps_chromosome(self):
        c = [1, 0, 1, 1, 0]
        self.assertEqual(bit_flip_mutation(c, 0.0), c)

    def test_rate_one_flips_everything(self):
        self.assertEqual(bit_flip_mutation([1, 0, 1, 0], 1.0), [0, 1, 0, 1])

    def test_parent_not_modified(self):
        c = [1, 0, 1, 0]
        bit_flip_mutation(c, 0.5)
        self.assertEqual(c, [1, 0, 1, 0])

    def test_empty_child_is_repaired(self):
        self.assertEqual(bit_flip_mutation([1], 1.0), [1])  # would become [0] -> repaired
        for _ in range(100):
            self.assertGreaterEqual(sum(bit_flip_mutation([0, 0, 0], 0.0)), 1)

    def test_average_flips_close_to_rate(self):
        random.seed(0)
        base, trials, rate = [1] * 15 + [0] * 15, 2000, 0.1
        flips = sum(sum(a != b for a, b in zip(base, bit_flip_mutation(base, rate))) for _ in range(trials))
        self.assertAlmostEqual(flips / trials, 30 * rate, delta=0.3)

    def test_invalid_rate(self):
        with self.assertRaises(ValueError):
            bit_flip_mutation([1, 0], 1.5)

    def test_decay_endpoints(self):
        self.assertAlmostEqual(linear_decay_rate(0, 25), 0.10)
        self.assertAlmostEqual(linear_decay_rate(24, 25), 0.01)


class TestGA(unittest.TestCase):
    def test_smoke_and_elitism(self):
        X_train, X_test, y_train, y_test, _ = get_prepared_data()
        res = run_ga(X_train, y_train, GAParams(pop_size=6, generations=4), seed=1)
        self.assertEqual(len(res["best_hist"]), 4)
        self.assertTrue(all(b >= a - 1e-12 for a, b in zip(res["best_hist"], res["best_hist"][1:])))
        self.assertGreaterEqual(sum(res["best_chromosome"]), 1)

    def test_mu_plus_lambda_and_no_elitism_run(self):
        X_train, *_ = get_prepared_data()
        r = run_ga(X_train, X_train.iloc[:, 0] > X_train.iloc[:, 0].median(),
                   GAParams(survivor="mu_plus_lambda", pop_size=6, generations=4), seed=2)
        self.assertTrue(all(b >= a - 1e-12 for a, b in zip(r["best_hist"], r["best_hist"][1:])))
        run_ga(X_train, X_train.iloc[:, 0] > X_train.iloc[:, 0].median(),
               GAParams(elitism=0, pop_size=6, generations=3), seed=2)

    def test_all_selection_crossover_combinations_run(self):
        X_train, *_ = get_prepared_data()
        for sel in ("tournament", "roulette"):
            for cx in ("single", "two", "uniform"):
                run_ga(X_train, X_train.iloc[:, 0] > X_train.iloc[:, 0].median(),
                       GAParams(selection=sel, crossover=cx, pop_size=4, generations=2), seed=0)


if __name__ == "__main__":
    unittest.main()
