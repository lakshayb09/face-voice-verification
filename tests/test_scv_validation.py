"""SCV speaker-disjoint validation, preprocessing isolation, cosine scoring and score direction."""

import dataclasses
import inspect
import unittest

import numpy as np
import torch

from flag2027.eer import HIGHER_IS_MATCH, LOWER_IS_MATCH, compute_eer
from flag2027.model import match_scores
from flag2027.scv import SCVModel, cosine_distance, cosine_scores
from flag2027.scv_data import (
    SpeakerLeakageError,
    assert_speaker_disjoint,
    prepare_scv_data,
    validate_scv,
    windowed_selection,
)
from flag2027.scv_train import build_model
from tests.scv_fixtures import CPU, prepared, scv_config, synthetic_training


class SpeakerDisjointTests(unittest.TestCase):
    def test_no_identity_on_both_sides(self):
        for seed in range(1, 6):
            with self.subTest(split_seed=seed):
                config, data, _ = prepared(scv_config(split_seed=seed))
                self.assertEqual(set(data.train_speakers) & set(data.val_speakers), set())
                self.assertEqual(set(np.unique(data.train_speaker_ids)) & set(np.unique(data.val_speaker_ids)), set())
                self.assertEqual(set(data.train_speakers) | set(data.val_speakers), {f"f{i:02d}" for i in range(5)}
                                 | {f"m{i:02d}" for i in range(5)})

    def test_split_is_gender_stratified_and_reproducible(self):
        _, a, _ = prepared(scv_config(split_seed=3))
        _, b, _ = prepared(scv_config(split_seed=3))
        self.assertEqual(a.val_speakers, b.val_speakers)
        self.assertEqual(sorted(s[0] for s in a.val_speakers), ["f", "f", "m", "m"])

    def test_row_counts_add_up(self):
        training, _ = synthetic_training()
        _, data, _ = prepared()
        self.assertEqual(data.train_face.size(0) + data.val_face.size(0), training.face.shape[0])
        self.assertEqual(data.train_targets.size(0), data.train_face.size(0))

    def test_assert_speaker_disjoint_detects_leaks(self):
        assert_speaker_disjoint(["a", "b"], ["c"], np.array(["a", "b"]), np.array(["c"]))
        with self.assertRaises(SpeakerLeakageError):
            assert_speaker_disjoint(["a", "b"], ["b"])
        with self.assertRaises(SpeakerLeakageError):  # lists disjoint, rows leak
            assert_speaker_disjoint(["a"], ["c"], np.array(["a", "c"]), np.array(["c"]))
        with self.assertRaises(SpeakerLeakageError):
            assert_speaker_disjoint(["a"], ["c"], np.array(["a"]), np.array(["d"]))

    def test_local_pairs_use_validation_rows_only_with_correct_labels(self):
        _, data, _ = prepared()
        ids = data.val_speaker_ids
        n_val = data.val_face.size(0)
        for key, pairs in data.local_pairs.items():
            self.assertLess(int(pairs.face_rows.max()), n_val)
            self.assertLess(int(pairs.voice_rows.max()), n_val)
            same = ids[pairs.face_rows] == ids[pairs.voice_rows]
            self.assertTrue(np.array_equal(same, pairs.labels == 1), key)
        gender = np.array([str(s)[0] for s in ids])  # synthetic speaker ids start with their gender
        g = data.local_pairs["local_gender_english"]
        self.assertTrue(np.array_equal(gender[g.face_rows], gender[g.voice_rows]))

    def test_preprocessing_never_sees_validation_rows(self):
        config, data, model = prepared()
        changed = dataclasses.replace(data, val_face=data.val_face * 0 + 7.0, val_voice=data.val_voice * 0 - 3.0)
        other = build_model(config, changed, len(data.class_mapping), CPU)
        for name, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(tensor, other.state_dict()[name]), name)

    def test_cross_split_duplicate_vectors_are_counted(self):
        training, genders = synthetic_training()
        config = scv_config()
        clean = prepare_scv_data(training, genders, config)
        self.assertEqual((clean.cross_split_duplicate_face_rows, clean.cross_split_duplicate_voice_rows), (0, 0))
        val_speaker = clean.val_speakers[0]
        train_row = int(np.flatnonzero(training.speaker_ids == clean.train_speakers[0])[0])
        val_row = int(np.flatnonzero(training.speaker_ids == val_speaker)[0])
        face = training.face.copy()
        face[val_row] = face[train_row]
        dup = prepare_scv_data(dataclasses.replace(training, face=face), genders, config)
        self.assertEqual(dup.cross_split_duplicate_face_rows, 1)

    def test_validation_reports_both_conditions(self):
        config, data, model = prepared()
        out = validate_scv(model, data, config, CPU)
        for key in ("local_standard_english_eer_percent", "local_gender_english_eer_percent", "selection_eer_percent"):
            self.assertIn(key, out)
            self.assertTrue(0 <= out[key] <= 100)
        self.assertAlmostEqual(out["selection_eer_percent"], (out["local_standard_english_eer_percent"]
                                                             + out["local_gender_english_eer_percent"]) / 2)

    def test_windowed_selection(self):
        self.assertIsNone(windowed_selection([1.0], 2))
        self.assertEqual(windowed_selection([5.0, 1.0, 3.0], 2), 2.0)
        self.assertEqual(windowed_selection([5.0], 1), 5.0)
        with self.assertRaises(ValueError):
            windowed_selection([1.0], 0)


class ScoringTests(unittest.TestCase):
    def test_cosine_direction_matching_scores_higher(self):
        face = torch.nn.functional.normalize(torch.randn(6, 8, generator=torch.Generator().manual_seed(0)), dim=1)
        voice_match = torch.nn.functional.normalize(face + 0.05 * torch.randn(6, 8), dim=1)
        voice_other = voice_match[torch.tensor([1, 2, 3, 4, 5, 0])]
        self.assertTrue(torch.all(cosine_scores(face, voice_match) > cosine_scores(face, voice_other)))
        self.assertTrue(torch.all(cosine_distance(face, voice_match) < cosine_distance(face, voice_other)))

    def test_distance_with_lower_is_match_equals_cosine_with_higher_is_match(self):
        g = torch.Generator().manual_seed(1)
        face = torch.nn.functional.normalize(torch.randn(200, 8, generator=g), dim=1)
        voice = torch.nn.functional.normalize(torch.randn(200, 8, generator=g), dim=1)
        labels = (torch.rand(200, generator=g) < 0.5).long().numpy()
        cos = cosine_scores(face, voice).numpy()
        dist = cosine_distance(face, voice).numpy()
        a = compute_eer(cos, labels, score_direction=HIGHER_IS_MATCH).eer
        b = compute_eer(dist, labels, score_direction=LOWER_IS_MATCH).eer
        c = compute_eer(match_scores(face, voice).numpy(), labels, score_direction=HIGHER_IS_MATCH).eer
        self.assertAlmostEqual(a, b, places=12)
        self.assertAlmostEqual(a, c, places=9)  # -euclidean on unit vectors ranks like cosine
        # Using the wrong direction flips the EER.
        flipped = compute_eer(dist, labels, score_direction=HIGHER_IS_MATCH).eer
        self.assertAlmostEqual(flipped, 1 - a, places=6)

    def test_cosine_range_and_identity(self):
        x = torch.nn.functional.normalize(torch.randn(4, 5), dim=1)
        self.assertTrue(torch.allclose(cosine_scores(x, x), torch.ones(4)))
        self.assertTrue(torch.allclose(cosine_scores(x, -x), -torch.ones(4)))
        self.assertTrue(torch.allclose(cosine_distance(x, x), torch.zeros(4), atol=1e-6))
        with self.assertRaises(ValueError):
            cosine_scores(x, x[:3])

    def test_scores_are_row_independent_in_eval(self):
        config, data, model = prepared()
        model.eval()
        f, v = data.val_face[:10], data.val_voice[:10]
        all_at_once = model.score_pairs(f, v)
        one_by_one = torch.cat([model.score_pairs(f[i:i + 1], v[i:i + 1]) for i in range(10)])
        self.assertTrue(torch.allclose(all_at_once, one_by_one, atol=1e-6))

    def test_no_gender_at_inference(self):
        params = set(inspect.signature(SCVModel.forward).parameters)
        self.assertEqual(params, {"self", "face", "voice"})
        self.assertEqual(set(inspect.signature(SCVModel.score_pairs).parameters), {"self", "face", "voice"})
        _, _, model = prepared()
        self.assertFalse(any("gender" in name for name in model.state_dict()))

    def test_unfitted_model_refuses_to_score(self):
        model = SCVModel(scv_config(), 4)
        with self.assertRaises(RuntimeError):
            model.score_pairs(torch.zeros(1, 16), torch.zeros(1, 8))

    def test_missing_or_bad_modality_is_rejected_at_inference(self):
        _, data, model = prepared()
        model.eval()
        face = data.val_face[:2].clone()
        face[1, 0] = float("nan")
        with self.assertRaises(ValueError):
            model.score_pairs(face, data.val_voice[:2])
        with self.assertRaises(ValueError):
            model.score_pairs(data.val_face[:2, :5], data.val_voice[:2])
        with self.assertRaises(ValueError):
            model.score_pairs(data.val_face[:2], data.val_voice[:3])

    def test_single_row_and_zero_vector(self):
        _, data, model = prepared()
        model.eval()
        s = model.score_pairs(torch.zeros(1, 16), torch.zeros(1, 8))
        self.assertEqual(s.shape, (1,))
        self.assertTrue(torch.isfinite(s).all())


if __name__ == "__main__":
    unittest.main()
