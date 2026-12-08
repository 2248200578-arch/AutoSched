"""Regression tests for AutoSched's model and optimizer."""
import unittest

from autosched import GeneticAlgorithm, TimetablingProblem


class AutoSchedTests(unittest.TestCase):
    def setUp(self):
        self.problem = TimetablingProblem()

    def test_representative_seed_is_feasible(self):
        result = GeneticAlgorithm(self.problem).run(117)
        self.assertEqual(result.best_score.hard, 0)
        self.assertEqual(result.best_score.cost, 8.5)
        self.assertEqual(result.evaluations, 20080)

    def test_export_contains_every_course_once(self):
        result = GeneticAlgorithm(self.problem, population_size=30, generations=30).run(7)
        rows = self.problem.timetable_rows(result.best_chromosome)
        self.assertEqual(len(rows), len(self.problem.events))
        self.assertEqual(len({row["course"] for row in rows}), len(self.problem.events))

    def test_invalid_chromosome_is_rejected(self):
        with self.assertRaises(ValueError):
            self.problem.evaluate([0])
        with self.assertRaises(ValueError):
            self.problem.evaluate([999] * len(self.problem.events))

    def test_hard_constraint_components(self):
        chromosome = [0] * len(self.problem.events)
        score = self.problem.evaluate(chromosome)
        self.assertGreater(score.room_clashes, 0)
        self.assertGreater(score.lecturer_clashes, 0)
        self.assertGreater(score.group_clashes, 0)
        self.assertGreater(score.hard, 0)


if __name__ == "__main__":
    unittest.main()
