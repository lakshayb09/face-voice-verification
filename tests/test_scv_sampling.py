"""Gender-balanced P x K sampling: gender constraints, identity separation, reproducibility, edges."""

import unittest
from collections import Counter

import numpy as np

from flag2027.scv_sampling import MIXED, GenderBalancedPKSampler, negative_gender_counts


def population(n_f=6, n_m=6, rows_per_identity=5):
    """Identities 0..n_f-1 are gender 0, the rest gender 1. Rows grouped by identity."""
    ids = np.repeat(np.arange(n_f + n_m), rows_per_identity)
    genders = (ids >= n_f).astype(int)
    return ids, genders


class SameGenderTests(unittest.TestCase):
    def test_single_gender_batches_have_only_same_gender_negatives(self):
        ids, genders = population()
        sampler = GenderBalancedPKSampler(ids, genders, 4, 2, 1.0, seed=0)
        for batch in sampler.epoch() + sampler.epoch():
            self.assertNotEqual(batch.gender, MIXED)
            self.assertEqual(set(genders[batch.rows]), {batch.gender})
            same, total = negative_gender_counts(ids, genders, batch.rows)
            self.assertGreater(total, 0)
            self.assertEqual(same, total)

    def test_single_gender_batches_alternate_genders(self):
        ids, genders = population()
        sampler = GenderBalancedPKSampler(ids, genders, 4, 2, 1.0, seed=0, batches_per_epoch=10)
        self.assertEqual([b.gender for b in sampler.epoch()], [0, 1] * 5)

    def test_mixed_batches_are_gender_balanced(self):
        ids, genders = population()
        sampler = GenderBalancedPKSampler(ids, genders, 4, 2, 0.0, seed=0, batches_per_epoch=20)
        for batch in sampler.epoch():
            self.assertEqual(batch.gender, MIXED)
            per_gender = Counter((np.unique(ids[batch.rows]) >= 6).tolist())  # identities >= 6 are gender 1
            self.assertEqual(sorted(per_gender.values()), [2, 2])
            # 4 identities x 2 rows: each anchor has 6 negatives, 2 of them same-gender.
            same, total = negative_gender_counts(ids, genders, batch.rows)
            self.assertAlmostEqual(same / total, 2 / 6)

    def test_odd_identities_per_batch_alternate_the_extra(self):
        ids, genders = population()
        sampler = GenderBalancedPKSampler(ids, genders, 5, 1, 0.0, seed=0, batches_per_epoch=4)
        majority = []
        for batch in sampler.epoch():
            counts = Counter(genders[batch.rows])
            majority.append(max(counts, key=counts.get))
            self.assertEqual(sorted(counts.values()), [2, 3])
        self.assertEqual(majority, [0, 1, 0, 1])

    def test_fraction_is_respected_on_average(self):
        ids, genders = population()
        sampler = GenderBalancedPKSampler(ids, genders, 4, 1, 0.3, seed=1, batches_per_epoch=2000)
        share = np.mean([b.gender != MIXED for b in sampler.epoch()])
        self.assertAlmostEqual(share, 0.3, delta=0.04)


class IdentitySeparationTests(unittest.TestCase):
    def test_identities_distinct_and_rows_belong_to_them(self):
        ids, genders = population()
        sampler = GenderBalancedPKSampler(ids, genders, 6, 3, 0.5, seed=2, batches_per_epoch=50)
        for batch in sampler.epoch():
            counts = Counter(ids[batch.rows])
            self.assertEqual(len(counts), 6)
            self.assertTrue(all(c == 3 for c in counts.values()))
            self.assertEqual(len(set(batch.rows.tolist())), batch.rows.size)  # no row twice

    def test_identities_are_used_equally(self):
        ids, genders = population(n_f=6, n_m=6)
        # 50 single-gender batches of 3 from 6 identities per gender: 25 per gender -> 75 draws -> 12.5 each.
        sampler = GenderBalancedPKSampler(ids, genders, 3, 1, 1.0, seed=3, batches_per_epoch=48)
        counts = Counter(int(ids[r]) for b in sampler.epoch() for r in b.rows)
        self.assertEqual(set(counts), set(range(12)))
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)

    def test_identity_balance_ignores_clip_counts(self):
        # Gender 0: identity 0 has 100 rows, identity 1 has 2. Each is still drawn equally often.
        ids = np.concatenate([np.zeros(100, int), np.ones(2, int), np.full(2, 2), np.full(2, 3)])
        genders = np.array([0] * 102 + [1] * 4)
        sampler = GenderBalancedPKSampler(ids, genders, 2, 1, 0.0, seed=4, batches_per_epoch=40)
        counts = Counter(int(ids[r]) for b in sampler.epoch() for r in b.rows)
        self.assertEqual(counts[0], 20)
        self.assertEqual(counts[1], 20)

    def test_negative_gender_counts_exact(self):
        ids = np.array([0, 0, 1, 2])
        genders = np.array([0, 0, 0, 1])
        same, total = negative_gender_counts(ids, genders, np.arange(4))
        # Ordered pairs with different identity: 12 - 2 (the 0-0 pairs) = 10; same-gender: (0,1)x2 + reverse = 4.
        self.assertEqual((same, total), (4, 10))


class ReproducibilityTests(unittest.TestCase):
    def test_same_seed_same_batches(self):
        ids, genders = population()
        a = GenderBalancedPKSampler(ids, genders, 4, 2, 0.5, seed=7).epoch()
        b = GenderBalancedPKSampler(ids, genders, 4, 2, 0.5, seed=7).epoch()
        self.assertEqual([x.rows.tolist() for x in a], [x.rows.tolist() for x in b])
        self.assertEqual([x.gender for x in a], [x.gender for x in b])

    def test_different_seed_differs(self):
        ids, genders = population()
        a = GenderBalancedPKSampler(ids, genders, 4, 2, 0.5, seed=7).epoch()
        b = GenderBalancedPKSampler(ids, genders, 4, 2, 0.5, seed=8).epoch()
        self.assertNotEqual([x.rows.tolist() for x in a], [x.rows.tolist() for x in b])

    def test_state_round_trip_continues_identically(self):
        ids, genders = population()
        a = GenderBalancedPKSampler(ids, genders, 4, 2, 0.5, seed=9)
        a.epoch()
        state = a.state_dict()
        expected = [x.rows.tolist() for x in a.epoch()]
        b = GenderBalancedPKSampler(ids, genders, 4, 2, 0.5, seed=999)
        b.load_state_dict(state)
        self.assertEqual([x.rows.tolist() for x in b.epoch()], expected)

    def test_does_not_touch_global_numpy_state(self):
        ids, genders = population()
        np.random.seed(0)
        before = np.random.get_state()[1].copy()
        GenderBalancedPKSampler(ids, genders, 4, 2, 0.5, seed=1).epoch()
        self.assertTrue(np.array_equal(before, np.random.get_state()[1]))


class EdgeCaseTests(unittest.TestCase):
    def test_identity_with_fewer_rows_than_k_contributes_all(self):
        ids = np.array([0, 1, 1, 1, 1, 2, 2, 2, 2])
        genders = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0])
        sampler = GenderBalancedPKSampler(ids, genders, 3, 3, 1.0, seed=0, batches_per_epoch=5)
        for batch in sampler.epoch():
            counts = Counter(ids[batch.rows])
            self.assertEqual(counts[0], 1)
            self.assertEqual(counts[1], 3)

    def test_p_larger_than_gender_pool_is_capped(self):
        ids, genders = population(n_f=3, n_m=3)
        sampler = GenderBalancedPKSampler(ids, genders, 10, 1, 1.0, seed=0, batches_per_epoch=4)
        for batch in sampler.epoch():
            self.assertEqual(len(set(ids[batch.rows])), 3)

    def test_gender_with_one_identity_never_gets_single_gender_batch(self):
        ids = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        genders = np.array([0, 0, 1, 1, 1, 1, 1, 1])
        sampler = GenderBalancedPKSampler(ids, genders, 2, 1, 1.0, seed=0, batches_per_epoch=6)
        for batch in sampler.epoch():
            self.assertEqual(batch.gender, 1)

    def test_only_one_identity_per_gender_falls_back_to_mixed(self):
        ids = np.array([0, 0, 1, 1])
        genders = np.array([0, 0, 1, 1])
        sampler = GenderBalancedPKSampler(ids, genders, 2, 2, 1.0, seed=0, batches_per_epoch=3)
        for batch in sampler.epoch():
            self.assertEqual(batch.gender, MIXED)
            self.assertEqual(set(ids[batch.rows]), {0, 1})

    def test_single_gender_population(self):
        ids = np.repeat(np.arange(4), 2)
        sampler = GenderBalancedPKSampler(ids, np.zeros(8, int), 2, 2, 0.0, seed=0)
        for batch in sampler.epoch():
            self.assertEqual(len(set(ids[batch.rows])), 2)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            GenderBalancedPKSampler(np.zeros(4, int), np.zeros(4, int), 2, 1, 0.5, 0)  # one identity
        with self.assertRaises(ValueError):
            GenderBalancedPKSampler(np.array([0, 0, 1]), np.array([0, 1, 1]), 2, 1, 0.5, 0)  # mixed gender id
        with self.assertRaises(ValueError):
            GenderBalancedPKSampler(np.array([0, 1]), np.array([0, 1]), 1, 1, 0.5, 0)
        with self.assertRaises(ValueError):
            GenderBalancedPKSampler(np.array([0, 1]), np.array([0, 1]), 2, 1, 1.5, 0)
        with self.assertRaises(ValueError):
            GenderBalancedPKSampler(np.array([], int), np.array([], int), 2, 1, 0.5, 0)


if __name__ == "__main__":
    unittest.main()
