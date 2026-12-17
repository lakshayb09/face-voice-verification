"""EER tests on synthetic data with results known in advance."""

import inspect
import unittest

import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from scipy.stats import norm
from sklearn import metrics

from flag2027.eer import HIGHER_IS_MATCH, LOWER_IS_MATCH, compute_eer


def eer(scores, labels, direction=HIGHER_IS_MATCH):
    return compute_eer(scores, labels, score_direction=direction).eer


class KnownValueTests(unittest.TestCase):
    def test_perfect_separation_is_zero(self):
        self.assertEqual(eer([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]), 0.0)

    def test_fully_inverted_scores_are_one(self):
        self.assertEqual(eer([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]), 1.0)

    def test_all_tied_scores_are_one_half(self):
        self.assertAlmostEqual(eer([5.0] * 6, [1, 1, 1, 0, 0, 0]), 0.5)

    def test_hand_computed_one_quarter(self):
        # At threshold 7: one of four non-matches accepted, one of four matches rejected.
        scores = [10, 9, 5, 8, 7, 6, 4, 3]
        labels = [1, 1, 1, 1, 0, 0, 0, 0]
        self.assertAlmostEqual(eer(scores, labels), 0.25)

    def test_hand_computed_one_half(self):
        self.assertAlmostEqual(eer([3, 2, 1, 0], [1, 0, 1, 0]), 0.5)

    def test_interpolated_crossing(self):
        # Points run (FAR 0, FRR 1), (0, .5), (1, .5), (1, 0): crossing at 0.5.
        self.assertAlmostEqual(eer([3, 2, 2, 1], [1, 0, 0, 1]), 0.5)

    def test_gaussian_scores_match_the_analytic_value(self):
        # For unit-variance classes separated by d, EER = Phi(-d / 2).
        rng = np.random.default_rng(0)
        for separation in (0.0, 1.0, 2.0):
            scores = np.concatenate([rng.normal(separation, 1, 200_000), rng.normal(0, 1, 200_000)])
            labels = np.concatenate([np.ones(200_000), np.zeros(200_000)])
            self.assertAlmostEqual(eer(scores, labels), norm.cdf(-separation / 2), delta=0.003)

    def test_imbalanced_classes_are_rates_not_counts(self):
        # FAR and FRR are rates within each class, so a 1:100 imbalance leaves the EER unchanged.
        rng = np.random.default_rng(1)
        scores = np.concatenate([rng.normal(2, 1, 2_000), rng.normal(0, 1, 200_000)])
        labels = np.concatenate([np.ones(2_000), np.zeros(200_000)])
        self.assertAlmostEqual(eer(scores, labels), norm.cdf(-1.0), delta=0.01)


class DirectionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2)
        self.labels = rng.integers(0, 2, 500)
        self.scores = rng.normal(size=500) + self.labels

    def test_direction_is_required(self):
        self.assertIs(
            inspect.signature(compute_eer).parameters["score_direction"].default,
            inspect.Parameter.empty)
        with self.assertRaises(TypeError):
            compute_eer([1.0, 0.0], [1, 0])

    def test_unknown_direction_is_rejected(self):
        with self.assertRaises(ValueError):
            compute_eer([1.0, 0.0], [1, 0], score_direction="higher")

    def test_wrong_direction_gives_one_minus_eer(self):
        right = eer(self.scores, self.labels, HIGHER_IS_MATCH)
        wrong = eer(self.scores, self.labels, LOWER_IS_MATCH)
        self.assertLess(right, 0.5)
        self.assertAlmostEqual(right + wrong, 1.0, places=12)

    def test_inversion_also_holds_with_ties(self):
        scores = np.round(self.scores)
        self.assertAlmostEqual(
            eer(scores, self.labels, HIGHER_IS_MATCH) + eer(scores, self.labels, LOWER_IS_MATCH),
            1.0, places=12)

    def test_negating_scores_and_direction_changes_nothing(self):
        self.assertAlmostEqual(eer(self.scores, self.labels, HIGHER_IS_MATCH),
                               eer(-self.scores, self.labels, LOWER_IS_MATCH), places=12)

    def test_distance_needs_lower_is_match(self):
        distances = [0.1, 0.2, 0.8, 0.9]
        labels = [1, 1, 0, 0]
        self.assertEqual(eer(distances, labels, LOWER_IS_MATCH), 0.0)
        self.assertEqual(eer(distances, labels, HIGHER_IS_MATCH), 1.0)


class InvarianceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.labels = rng.integers(0, 2, 400)
        self.scores = rng.normal(size=400) + self.labels
        self.base = eer(self.scores, self.labels)

    def test_only_ordering_matters(self):
        self.assertAlmostEqual(eer(self.scores * 1000 + 7, self.labels), self.base, places=12)
        self.assertAlmostEqual(eer(np.exp(self.scores), self.labels), self.base, places=12)

    def test_row_order_does_not_matter(self):
        permutation = np.random.default_rng(4).permutation(400)
        self.assertAlmostEqual(eer(self.scores[permutation], self.labels[permutation]), self.base, places=12)

    def test_tie_result_does_not_depend_on_row_order(self):
        scores = np.round(self.scores)
        permutation = np.random.default_rng(5).permutation(400)
        self.assertAlmostEqual(eer(scores[permutation], self.labels[permutation]), eer(scores, self.labels), places=12)


class ThresholdTests(unittest.TestCase):
    def assert_rates_match(self, scores, labels, direction):
        scores, labels = np.asarray(scores, float), np.asarray(labels)
        result = compute_eer(scores, labels, score_direction=direction)
        accepted = scores >= result.threshold if direction == HIGHER_IS_MATCH else scores <= result.threshold
        self.assertAlmostEqual(accepted[labels == 0].mean(), result.far_at_threshold, places=12)
        self.assertAlmostEqual((~accepted[labels == 1]).mean(), result.frr_at_threshold, places=12)
        self.assertGreaterEqual(result.far_at_threshold, result.frr_at_threshold)

    def test_threshold_reproduces_reported_rates(self):
        rng = np.random.default_rng(6)
        labels = rng.integers(0, 2, 300)
        scores = rng.normal(size=300) + labels
        self.assert_rates_match(scores, labels, HIGHER_IS_MATCH)
        self.assert_rates_match(-scores, labels, LOWER_IS_MATCH)
        self.assert_rates_match(np.round(scores), labels, HIGHER_IS_MATCH)

    def test_known_threshold_higher_and_lower(self):
        scores, labels = [0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]
        self.assertEqual(compute_eer(scores, labels, score_direction=HIGHER_IS_MATCH).threshold, 0.8)
        distances = [0.1, 0.2, 0.8, 0.9]
        self.assertEqual(compute_eer(distances, labels, score_direction=LOWER_IS_MATCH).threshold, 0.2)

    def test_counts_and_percent(self):
        result = compute_eer([3, 2, 1, 0], [1, 0, 1, 0], score_direction=HIGHER_IS_MATCH)
        self.assertEqual((result.n_matching, result.n_non_matching), (2, 2))
        self.assertAlmostEqual(result.eer_percent, 50.0)


class InputTests(unittest.TestCase):
    def assert_rejected(self, scores, labels):
        with self.assertRaises(ValueError):
            compute_eer(scores, labels, score_direction=HIGHER_IS_MATCH)

    def test_invalid_inputs(self):
        self.assert_rejected([1.0, 2.0], [1, 1])
        self.assert_rejected([1.0, 2.0], [0, 0])
        self.assert_rejected([1.0, float("nan")], [1, 0])
        self.assert_rejected([1.0, float("inf")], [1, 0])
        self.assert_rejected([1.0, 2.0], [1, 2])
        self.assert_rejected([1.0], [1, 0])
        self.assert_rejected([], [])


class SuppliedScorerComparisonTests(unittest.TestCase):
    """Compare with the supplied scorer's formula, which negates its input."""

    @staticmethod
    def supplied_formula(distance_scores, labels):
        fpr, tpr, _ = metrics.roc_curve(labels, -distance_scores)
        return brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0)

    def test_matches_on_random_data_when_directions_correspond(self):
        rng = np.random.default_rng(7)
        for size in (50, 500, 5000):
            labels = rng.integers(0, 2, size)
            distances = rng.normal(size=size) - labels
            ours = eer(distances, labels, LOWER_IS_MATCH)
            self.assertAlmostEqual(ours, self.supplied_formula(distances, labels), places=6)

    def test_similarity_file_through_supplied_formula_would_invert(self):
        # The concrete risk: if the live scorer negates, higher-is-match files score 1 - EER.
        rng = np.random.default_rng(8)
        labels = rng.integers(0, 2, 2000)
        similarity = rng.normal(size=2000) + labels
        ours = eer(similarity, labels, HIGHER_IS_MATCH)
        self.assertAlmostEqual(self.supplied_formula(similarity, labels), 1.0 - ours, places=6)


if __name__ == "__main__":
    unittest.main()
