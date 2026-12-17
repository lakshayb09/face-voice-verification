"""Experiment A1 tests: negative sampling, ranking loss, validation pairing, baseline equivalence."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from flag2027 import score_dev
from flag2027 import train as train_module
from flag2027.config import TrainConfig
from flag2027.data import TrainingSet
from flag2027.eer import HIGHER_IS_MATCH
from flag2027.evaluation import evaluate_local
from flag2027.model import FOP, match_scores, orthogonal_projection_loss
from flag2027.pairwise import NegativeSample, pairwise_ranking_loss, same_gender_fraction, sample_negatives
from flag2027.train import BEST_CHECKPOINT, LAST_CHECKPOINT, METRICS_FILE, load_checkpoint, prepare, run_training, validate
from tests.test_training import make_training_set, tiny_config

CPU = torch.device("cpu")


def generator(seed=0):
    return torch.Generator().manual_seed(seed)


def make_batch(n_identities=20, per_identity=3):
    """Half the identities have gender code 0 and half have code 1."""
    targets = torch.arange(n_identities).repeat_interleave(per_identity)
    return targets, (targets >= n_identities // 2).long()


def negatives_of(anchors, voice_negatives, face_negatives):
    return NegativeSample(torch.tensor(anchors), torch.tensor(voice_negatives), torch.tensor(face_negatives))


class NegativeSamplingTests(unittest.TestCase):
    def test_negatives_are_never_the_same_identity_or_row(self):
        targets, genders = make_batch(n_identities=4, per_identity=8)
        for seed in range(50):
            sample = sample_negatives(targets, genders, 0.5, generator(seed))
            self.assertEqual(sample.anchors.tolist(), list(range(targets.numel())))
            self.assertTrue(torch.all(targets[sample.anchors] != targets[sample.voice_negatives]))
            self.assertTrue(torch.all(targets[sample.anchors] != targets[sample.face_negatives]))
            self.assertTrue(torch.all(sample.anchors != sample.voice_negatives))
            self.assertTrue(torch.all(sample.anchors != sample.face_negatives))

    def test_about_half_of_negatives_share_the_anchor_gender(self):
        targets, genders = make_batch()
        fractions = [same_gender_fraction(sample_negatives(targets, genders, 0.5, generator(seed)), genders)
                     for seed in range(200)]
        self.assertAlmostEqual(float(np.mean(fractions)), 0.5, delta=0.03)

    def test_fraction_setting_is_exact_where_feasible(self):
        targets, genders = make_batch()
        for fraction, expected in ((1.0, 1.0), (0.0, 0.0)):
            sample = sample_negatives(targets, genders, fraction, generator())
            self.assertEqual(same_gender_fraction(sample, genders), expected)

    def test_falls_back_to_other_gender_when_no_same_gender_identity_exists(self):
        # Identity 0 is the only one of its gender, so its only negatives are of the other gender.
        targets = torch.tensor([0, 0, 1, 1, 2, 2])
        genders = torch.tensor([0, 0, 1, 1, 1, 1])
        sample = sample_negatives(targets, genders, 1.0, generator())
        self.assertEqual(sample.anchors.numel(), 6)
        self.assertTrue(torch.all(targets[sample.anchors] != targets[sample.voice_negatives]))
        self.assertTrue(torch.all(genders[sample.voice_negatives] == 1))

    def test_falls_back_to_same_gender_when_all_rows_share_a_gender(self):
        targets = torch.tensor([0, 0, 1, 1])
        sample = sample_negatives(targets, torch.zeros(4, dtype=torch.long), 0.0, generator())
        self.assertEqual(sample.anchors.numel(), 4)
        self.assertTrue(torch.all(targets[sample.anchors] != targets[sample.voice_negatives]))

    def test_a_batch_of_one_identity_has_no_usable_rows(self):
        sample = sample_negatives(torch.zeros(5, dtype=torch.long), torch.zeros(5, dtype=torch.long), 0.5, generator())
        self.assertEqual(sample.anchors.numel(), 0)
        self.assertEqual(same_gender_fraction(sample, torch.zeros(5, dtype=torch.long)), 0.0)

    def test_every_row_is_usable_once_two_identities_exist(self):
        targets = torch.tensor([0, 1, 1, 1])
        sample = sample_negatives(targets, torch.zeros(4, dtype=torch.long), 0.5, generator())
        self.assertEqual(sample.anchors.tolist(), [0, 1, 2, 3])

    def test_voice_and_face_negatives_differ_where_possible(self):
        targets, genders = make_batch()
        for seed in range(50):
            sample = sample_negatives(targets, genders, 0.5, generator(seed))
            self.assertTrue(torch.all(sample.voice_negatives != sample.face_negatives))

    def test_a_single_available_negative_is_used_for_both(self):
        targets = torch.tensor([0, 1])
        sample = sample_negatives(targets, torch.zeros(2, dtype=torch.long), 0.5, generator())
        self.assertEqual(sample.voice_negatives.tolist(), [1, 0])
        self.assertEqual(sample.face_negatives.tolist(), [1, 0])

    def test_negatives_are_rarely_reused_within_a_batch(self):
        targets, genders = make_batch(n_identities=44, per_identity=3)
        n = targets.numel()
        distinct = []
        for seed in range(20):
            sample = sample_negatives(targets, genders, 0.5, generator(seed))
            distinct += [sample.voice_negatives.unique().numel() / n, sample.face_negatives.unique().numel() / n]
        # Independent draws would give about 63% distinct. Real batches measured about 93%.
        self.assertGreater(float(np.mean(distinct)), 0.85)

    def test_reproducible_and_leaves_global_random_state_alone(self):
        targets, genders = make_batch()
        torch.manual_seed(5)
        before = torch.get_rng_state()
        first = sample_negatives(targets, genders, 0.5, generator(3))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        second = sample_negatives(targets, genders, 0.5, generator(3))
        third = sample_negatives(targets, genders, 0.5, generator(4))
        self.assertTrue(torch.equal(first.voice_negatives, second.voice_negatives))
        self.assertTrue(torch.equal(first.face_negatives, second.face_negatives))
        self.assertFalse(torch.equal(first.voice_negatives, third.voice_negatives))

    def test_bad_arguments_are_refused(self):
        targets, genders = make_batch()
        with self.assertRaises(ValueError):
            sample_negatives(targets, genders[:-1], 0.5, generator())
        with self.assertRaises(ValueError):
            sample_negatives(targets, genders, 1.5, generator())


class RankingLossTests(unittest.TestCase):
    # Row distances: d(f0,v0)=0, d(f0,v1)=1, d(f1,v0)=2, d(f1,v1)=1 (all on one axis).
    FACE = torch.tensor([[0.0], [2.0]])
    VOICE = torch.tensor([[0.0], [1.0]])

    def test_hand_computed_value(self):
        # Anchor 0 with j=1, k=1: hinge terms are max(0, 0.5+0-1)=0 and max(0, 0.5+0-2)=0.
        # Anchor 1 with j=0, k=0: positive d=1, d(f1,v0)=2 and d(f0,v1)=1.
        # Terms: max(0, 0.5+1-2)=0 and max(0, 0.5+1-1)=0.5. Loss = 0.5 * mean(0, 0.5) = 0.125.
        result = pairwise_ranking_loss(self.FACE, self.VOICE, negatives_of([0, 1], [1, 0], [1, 0]), margin=0.5)
        self.assertAlmostEqual(result.loss.item(), 0.125, places=6)
        self.assertAlmostEqual(result.active_fraction, 0.25)

    def test_voice_and_face_negatives_use_the_correct_modality(self):
        # With anchor 1 only: j replaces the voice and k replaces the face.
        face = torch.tensor([[0.0], [0.0], [10.0]])
        voice = torch.tensor([[0.0], [0.0], [3.0]])
        # Positive d(f1,v1)=0. d(f1,v2)=3 gives max(0, 5-3)=2. d(f2,v1)=10 gives max(0, 5-10)=0.
        result = pairwise_ranking_loss(face, voice, negatives_of([1], [2], [2]), margin=5.0)
        self.assertAlmostEqual(result.loss.item(), 0.5 * 2.0, places=6)

    def test_loss_is_zero_once_the_margin_is_met(self):
        face = torch.tensor([[0.0], [9.0]])
        voice = torch.tensor([[0.0], [9.0]])
        result = pairwise_ranking_loss(face, voice, negatives_of([0, 1], [1, 0], [1, 0]), margin=0.2)
        self.assertEqual(result.loss.item(), 0.0)
        self.assertEqual(result.active_fraction, 0.0)

    def test_margin_is_the_loss_when_all_embeddings_coincide(self):
        face, voice = torch.ones(2, 3), torch.ones(2, 3)
        result = pairwise_ranking_loss(face, voice, negatives_of([0, 1], [1, 0], [1, 0]), margin=0.2)
        self.assertAlmostEqual(result.loss.item(), 0.2, places=6)

    def test_uses_the_scoring_distance(self):
        torch.manual_seed(0)
        face, voice = torch.rand(3, 4), torch.rand(3, 4)
        result = pairwise_ranking_loss(face, voice, negatives_of([0], [1], [2]), margin=0.3)
        positive = -match_scores(face[[0]], voice[[0]])
        expected = 0.5 * (F.relu(0.3 + positive + match_scores(face[[0]], voice[[1]]))
                          + F.relu(0.3 + positive + match_scores(face[[2]], voice[[0]])))
        self.assertAlmostEqual(result.loss.item(), expected.item(), places=6)

    def test_empty_sample_is_zero_and_keeps_the_graph(self):
        face = torch.rand(2, 3, requires_grad=True)
        result = pairwise_ranking_loss(face, torch.rand(2, 3), negatives_of([], [], []), margin=0.2)
        self.assertEqual(result.loss.item(), 0.0)
        result.loss.backward()
        self.assertTrue(torch.all(face.grad == 0))

    def test_gradients_stay_finite_at_zero_distance(self):
        face = torch.zeros(2, 3, requires_grad=True)
        voice = torch.zeros(2, 3, requires_grad=True)
        result = pairwise_ranking_loss(face, voice, negatives_of([0, 1], [1, 0], [1, 0]), margin=0.2)
        result.loss.backward()
        self.assertTrue(torch.isfinite(face.grad).all())
        self.assertTrue(torch.isfinite(voice.grad).all())


class GradientFlowTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = FOP(16, 8, 4, dim_embed=8, mid_att_dim=8).train()
        self.targets, self.genders = make_batch(n_identities=4, per_identity=4)

    def backward(self):
        _, _, face, voice = self.model(torch.rand(16, 16), torch.rand(16, 8))
        negatives = sample_negatives(self.targets, self.genders, 0.5, generator())
        pairwise_ranking_loss(face, voice, negatives, margin=5.0).loss.backward()

    def test_reaches_both_branches(self):
        self.backward()
        for name in ("face_branch.fc1.0.weight", "voice_branch.fc1.0.weight"):
            gradient = self.model.get_parameter(name).grad
            self.assertIsNotNone(gradient, name)
            self.assertGreater(gradient.abs().sum().item(), 0.0, name)

    def test_leaves_the_classifier_and_gate_alone(self):
        self.backward()
        for name in ("logits_layer.weight", "fusion_layer.attention.1.weight"):
            self.assertIsNone(self.model.get_parameter(name).grad, name)


class PartnerDependentModel(nn.Module):
    """Each output depends on its partner, so any re-pairing of rows changes the score."""

    def forward(self, face, voice):
        trimmed = face[:, :voice.size(1)]
        return None, None, trimmed + 10.0 * voice, voice + 100.0 * trimmed


class ValidationPairingTests(unittest.TestCase):
    def setUp(self):
        self.training, self.genders = make_training_set()
        self.config = tiny_config()
        self.prepared = prepare(self.training, self.genders, self.config)

    def expected_report(self, model):
        scored = {}
        for key, pairs in self.prepared.local_pairs.items():
            rows = []
            for face_row, voice_row in zip(pairs.face_rows, pairs.voice_rows):
                _, _, face, voice = model(self.prepared.val_face[[face_row]], self.prepared.val_voice[[voice_row]])
                rows.append(match_scores(face, voice).item())
            scored[key] = (np.array(rows), pairs.labels)
        return evaluate_local(scored, score_direction=HIGHER_IS_MATCH)

    def test_each_pair_is_scored_with_its_actual_partner(self):
        model = PartnerDependentModel()
        with torch.no_grad():
            expected = self.expected_report(model)
        result = validate(model, self.prepared, self.config, CPU)
        for key, value in expected.results.items():
            self.assertAlmostEqual(result[f"{key}_eer_percent"], value.eer_percent, places=6)

    def test_the_model_receives_exactly_the_defined_pairs_in_order(self):
        seen = []

        class Recorder(PartnerDependentModel):
            def forward(self, face, voice):
                seen.append((face.clone(), voice.clone()))
                return super().forward(face, voice)

        validate(Recorder(), self.prepared, self.config, CPU)
        faces = torch.cat([face for face, _ in seen])
        voices = torch.cat([voice for _, voice in seen])
        expected_faces, expected_voices = [], []
        for pairs in self.prepared.local_pairs.values():
            expected_faces.append(self.prepared.val_face[pairs.face_rows])
            expected_voices.append(self.prepared.val_voice[pairs.voice_rows])
        self.assertTrue(torch.equal(faces, torch.cat(expected_faces)))
        self.assertTrue(torch.equal(voices, torch.cat(expected_voices)))

    def test_both_english_conditions_are_reported(self):
        model = FOP(16, 8, len(self.prepared.class_mapping), 8, 8)
        result = validate(model, self.prepared, self.config, CPU)
        conditions = [result["local_standard_english_eer_percent"], result["local_gender_english_eer_percent"]]
        self.assertAlmostEqual(result["selection_eer_percent"], sum(conditions) / 2)

    def test_fop_scores_match_the_old_embed_then_pair_method(self):
        # FOP embeddings ignore the partner, so correcting validation cannot change baseline EERs.
        torch.manual_seed(0)
        model = FOP(16, 8, len(self.prepared.class_mapping), 8, 8).eval()
        with torch.no_grad():
            _, _, face, voice = model(self.prepared.val_face, self.prepared.val_voice)
            for pairs in self.prepared.local_pairs.values():
                old = match_scores(face[pairs.face_rows], voice[pairs.voice_rows])
                _, _, pair_face, pair_voice = model(
                    self.prepared.val_face[pairs.face_rows], self.prepared.val_voice[pairs.voice_rows])
                self.assertTrue(torch.allclose(old, match_scores(pair_face, pair_voice), atol=1e-6))

    def test_validation_changes_no_random_state_or_labels(self):
        before = {key: pairs.labels.copy() for key, pairs in self.prepared.local_pairs.items()}
        model = FOP(16, 8, len(self.prepared.class_mapping), 8, 8)
        rng_state = torch.get_rng_state()
        validate(model, self.prepared, self.config, CPU)
        self.assertTrue(torch.equal(rng_state, torch.get_rng_state()))
        for key, pairs in self.prepared.local_pairs.items():
            self.assertTrue(np.array_equal(before[key], pairs.labels))


class PrepareTests(unittest.TestCase):
    def test_gender_codes_follow_each_rows_speaker(self):
        training, genders = make_training_set()
        prepared = prepare(training, genders, tiny_config())
        speakers = np.array([s for s in training.speaker_ids if s in prepared.train_speakers])
        expected = [0 if genders[str(s)] == "f" else 1 for s in speakers]
        self.assertEqual(prepared.train_genders.tolist(), expected)

    def test_labels_shared_by_two_speakers_are_refused(self):
        with self.assertRaisesRegex(ValueError, "one-to-one"):
            train_module._train_gender_codes(np.array([0, 0]), np.array(["f00", "f01"]), {"f00": "f", "f01": "f"})

    def test_one_speaker_with_two_labels_is_refused(self):
        with self.assertRaisesRegex(ValueError, "one-to-one"):
            train_module._train_gender_codes(np.array([0, 1]), np.array(["f00", "f00"]), {"f00": "f"})

    def test_config_values_are_validated(self):
        for overrides in ({"pair_loss_weight": -1.0}, {"pair_loss_weight": float("inf")}, {"pair_margin": -0.1},
                          {"pair_same_gender_fraction": 1.5}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                TrainConfig(**overrides)

    def test_defaults_are_the_baseline(self):
        config = TrainConfig()
        self.assertEqual(config.pair_loss_weight, 0.0)
        self.assertEqual(config.pair_margin, 0.2)
        self.assertEqual(config.pair_same_gender_fraction, 0.5)

    def test_older_config_without_pair_fields_still_loads(self):
        values = TrainConfig().to_dict()
        for name in ("pair_loss_weight", "pair_margin", "pair_same_gender_fraction", "pair_sampling_seed"):
            del values[name]
        self.assertEqual(TrainConfig.from_dict(values), TrainConfig())


def reference_baseline_run(prepared, config, epochs):
    """The objective and loop as they were before A1, kept here as a frozen reference."""
    train_module.set_seed(config.seed)
    model = train_module.build_model(config, len(prepared.class_mapping), CPU)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    batch_order = torch.Generator().manual_seed(config.seed)
    for _ in range(epochs):
        model.train()
        permutation = torch.randperm(prepared.train_targets.size(0), generator=batch_order)
        for index in range(permutation.size(0) // config.batch_size):
            rows = permutation[index * config.batch_size:(index + 1) * config.batch_size]
            targets = prepared.train_targets[rows]
            fused, logits, _, _ = model(prepared.train_face[rows], prepared.train_voice[rows])
            loss = F.cross_entropy(logits, targets) + config.alpha * orthogonal_projection_loss(fused, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model


class RunHelpers(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.training, self.genders = make_training_set()

    def run_loop(self, name, config, resume=False):
        prepared = prepare(self.training, self.genders, config)
        with contextlib.redirect_stderr(io.StringIO()):
            return run_training(prepared, config, self.dir / name, CPU, resume=resume)

    def weights(self, name):
        return load_checkpoint(self.dir / name / LAST_CHECKPOINT, CPU)["model"]

    def metrics(self, name):
        return [json.loads(line) for line in (self.dir / name / METRICS_FILE).read_text().splitlines()]

    def assert_same_weights(self, first, second):
        self.assertEqual(list(first), list(second))
        for name, value in first.items():
            self.assertTrue(torch.equal(value, second[name]), name)

    def interrupted_run(self, name, config, stop_at_epoch):
        real = train_module.train_one_epoch
        calls = {"n": 0}

        class Interrupt(Exception):
            pass

        def stop(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == stop_at_epoch:
                raise Interrupt
            return real(*args, **kwargs)

        with mock.patch.object(train_module, "train_one_epoch", stop), self.assertRaises(Interrupt):
            self.run_loop(name, config)


class BaselineEquivalenceTests(RunHelpers):
    def test_weight_zero_is_bit_identical_to_the_frozen_baseline(self):
        config = tiny_config(max_epochs=3)
        self.run_loop("a", config)
        reference = reference_baseline_run(prepare(self.training, self.genders, config), config, 3)
        self.assert_same_weights(self.weights("a"), reference.state_dict())

    def test_pair_settings_have_no_effect_at_weight_zero(self):
        self.run_loop("a", tiny_config())
        self.run_loop("b", tiny_config(pair_margin=0.9, pair_same_gender_fraction=0.1, pair_sampling_seed=7))
        self.assert_same_weights(self.weights("a"), self.weights("b"))
        for first, second in zip(self.metrics("a"), self.metrics("b")):
            self.assertEqual(first, second)

    def test_weight_zero_logs_no_pair_metrics(self):
        self.run_loop("a", tiny_config())
        self.assertFalse([name for name in self.metrics("a")[0] if "pair" in name])

    def test_weight_zero_scores_equal_the_baseline_scores(self):
        config = tiny_config(max_epochs=3)
        self.run_loop("a", config)
        prepared = prepare(self.training, self.genders, config)
        reference = reference_baseline_run(prepared, config, 3).eval()
        with torch.no_grad():
            _, _, face, voice = reference(prepared.val_face, prepared.val_voice)
        model, _, _ = score_dev.load_model(self.dir / "a" / LAST_CHECKPOINT, CPU)
        scores = score_dev.score_pairs(model, prepared.val_face.numpy(), prepared.val_voice.numpy(), "none",
                                       HIGHER_IS_MATCH, prepared.val_face.size(0), CPU)
        self.assertTrue(np.array_equal(scores, match_scores(face, voice).numpy().astype(np.float64)))

    def epoch_inputs(self, config):
        """Run one epoch, returning every batch's inputs and the global random state afterwards."""
        prepared = prepare(self.training, self.genders, config)
        train_module.set_seed(config.seed)
        model = train_module.build_model(config, len(prepared.class_mapping), CPU)
        inputs = []
        model.register_forward_pre_hook(lambda _, args: inputs.append((args[0].clone(), args[1].clone())))
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        train_module.train_one_epoch(model, optimizer, prepared, config, CPU,
                                     torch.Generator().manual_seed(config.seed),
                                     torch.Generator().manual_seed(config.pair_sampling_seed))
        return inputs, torch.get_rng_state()

    def test_positive_weight_keeps_the_batches_and_dropout_draws(self):
        baseline_inputs, baseline_rng = self.epoch_inputs(tiny_config())
        pair_inputs, pair_rng = self.epoch_inputs(tiny_config(pair_loss_weight=1.0))
        self.assertEqual(len(baseline_inputs), len(pair_inputs))
        for (face, voice), (pair_face, pair_voice) in zip(baseline_inputs, pair_inputs):
            self.assertTrue(torch.equal(face, pair_face))
            self.assertTrue(torch.equal(voice, pair_voice))
        # One forward pass per batch in both runs, so the same random numbers were consumed.
        self.assertTrue(torch.equal(baseline_rng, pair_rng))

    def test_positive_weight_changes_both_branches(self):
        self.run_loop("baseline", tiny_config())
        self.run_loop("pair", tiny_config(pair_loss_weight=1.0, pair_margin=5.0))
        baseline, pair = self.weights("baseline"), self.weights("pair")
        for name in ("face_branch.fc1.0.weight", "voice_branch.fc1.0.weight"):
            self.assertFalse(torch.equal(baseline[name], pair[name]), name)

    @unittest.skipUnless(torch.cuda.is_available(), "Needs a CUDA device.")
    def test_pair_loss_trains_on_gpu(self):
        config = tiny_config(max_epochs=1, pair_loss_weight=1.0)
        prepared = prepare(self.training, self.genders, config)
        with contextlib.redirect_stderr(io.StringIO()):
            run_training(prepared, config, self.dir / "gpu", torch.device("cuda"))
        self.assertGreaterEqual(self.metrics("gpu")[0]["train_pair_loss"], 0.0)

    def test_a_missing_generator_is_refused_when_the_pair_loss_is_on(self):
        config = tiny_config(pair_loss_weight=1.0)
        prepared = prepare(self.training, self.genders, config)
        model = train_module.build_model(config, len(prepared.class_mapping), CPU)
        optimizer = torch.optim.Adam(model.parameters())
        with self.assertRaisesRegex(ValueError, "pair_generator"):
            train_module.train_one_epoch(model, optimizer, prepared, config, CPU, generator())

    def test_positive_weight_logs_pair_metrics(self):
        self.run_loop("a", tiny_config(pair_loss_weight=1.0))
        row = self.metrics("a")[0]
        self.assertGreaterEqual(row["train_pair_loss"], 0.0)
        self.assertTrue(0.0 <= row["train_pair_active_fraction"] <= 1.0)
        self.assertTrue(0.0 <= row["train_pair_same_gender_fraction"] <= 1.0)

    def test_total_loss_includes_the_weighted_pair_term(self):
        config = tiny_config(max_epochs=1, pair_loss_weight=3.0)
        self.run_loop("a", config)
        row = self.metrics("a")[0]
        expected = row["train_ce_loss"] + config.alpha * row["train_opl_loss"] + 3.0 * row["train_pair_loss"]
        self.assertAlmostEqual(row["train_loss"], expected, places=5)


class CheckpointTests(RunHelpers):
    def test_pair_config_round_trips_through_the_checkpoint(self):
        config = tiny_config(pair_loss_weight=1.5, pair_margin=0.3, pair_same_gender_fraction=0.25,
                             pair_sampling_seed=9)
        self.run_loop("a", config)
        for checkpoint in (LAST_CHECKPOINT, BEST_CHECKPOINT):
            state = load_checkpoint(self.dir / "a" / checkpoint, CPU)
            self.assertEqual(TrainConfig.from_dict(state["config"]), config)
            self.assertIn("pair_generator_state", state)

    def test_resume_with_pair_loss_equals_an_uninterrupted_run(self):
        config = tiny_config(max_epochs=4, pair_loss_weight=1.0)
        self.run_loop("full", config)
        self.interrupted_run("resumed", config, stop_at_epoch=3)
        self.run_loop("resumed", config, resume=True)
        self.assert_same_weights(self.weights("full"), self.weights("resumed"))
        self.assertEqual(self.metrics("full"), self.metrics("resumed"))

    def test_resume_refuses_a_changed_pair_setting(self):
        self.run_loop("a", tiny_config(pair_loss_weight=1.0))
        with self.assertRaisesRegex(ValueError, "different configuration"):
            self.run_loop("a", tiny_config(pair_loss_weight=2.0), resume=True)

    def strip_to_old_format(self, path):
        state = torch.load(path, map_location=CPU, weights_only=True)
        del state["pair_generator_state"]
        for name in ("pair_loss_weight", "pair_margin", "pair_same_gender_fraction", "pair_sampling_seed"):
            del state["config"][name]
        torch.save(state, path)

    def test_a_pre_a1_checkpoint_resumes_to_the_uninterrupted_result(self):
        config = tiny_config(max_epochs=3)
        self.run_loop("full", config)
        self.interrupted_run("old", config, stop_at_epoch=3)
        self.strip_to_old_format(self.dir / "old" / LAST_CHECKPOINT)
        self.run_loop("old", config, resume=True)
        self.assert_same_weights(self.weights("full"), self.weights("old"))

    def test_a_pre_a1_checkpoint_loads_and_scores_identically(self):
        self.run_loop("a", tiny_config())
        expected_model, _, _ = score_dev.load_model(self.dir / "a" / BEST_CHECKPOINT, CPU)
        self.strip_to_old_format(self.dir / "a" / BEST_CHECKPOINT)
        model, config, _ = score_dev.load_model(self.dir / "a" / BEST_CHECKPOINT, CPU)
        self.assertEqual(config.pair_loss_weight, 0.0)
        face, voice = self.training.face[:6], self.training.voice[:6]
        first = score_dev.score_pairs(model, face, voice, "none", HIGHER_IS_MATCH, 4, CPU)
        second = score_dev.score_pairs(expected_model, face, voice, "none", HIGHER_IS_MATCH, 4, CPU)
        self.assertTrue(np.array_equal(first, second))

    def test_an_a1_checkpoint_works_with_the_scoring_interface(self):
        self.run_loop("a", tiny_config(pair_loss_weight=1.0))
        model, config, state = score_dev.load_model(self.dir / "a" / BEST_CHECKPOINT, CPU)
        self.assertEqual(config.pair_loss_weight, 1.0)
        self.assertGreater(state["epoch"], 0)
        face, voice = self.training.face[:6], self.training.voice[:6]
        scores = score_dev.score_pairs(model, face, voice, "none", HIGHER_IS_MATCH, 4, CPU)
        with torch.no_grad():
            _, _, face_out, voice_out = model(torch.from_numpy(face), torch.from_numpy(voice))
        self.assertTrue(np.allclose(scores, match_scores(face_out, voice_out).numpy()))

    def test_an_existing_a1_run_is_not_overwritten(self):
        self.run_loop("a", tiny_config(pair_loss_weight=1.0))
        with self.assertRaises(FileExistsError):
            self.run_loop("a", tiny_config(pair_loss_weight=1.0))


class CommandLineTests(unittest.TestCase):
    def test_pair_options_are_parsed_with_their_types(self):
        captured = {}

        def capture(prepared, config, output_dir, device, resume):
            captured["config"] = config
            return {}

        training, genders = make_training_set()
        with mock.patch.object(train_module, "resolve_data_root", return_value=Path("unused")), \
                mock.patch.object(train_module, "load_training_set", return_value=training), \
                mock.patch.object(train_module, "read_gender_metadata", return_value=genders), \
                mock.patch.object(train_module, "run_training", capture), \
                contextlib.redirect_stdout(io.StringIO()):
            train_module.main(["--data-root", "unused", "--output-dir", "unused", "--device", "cpu",
                               "--face-dim", "16", "--voice-dim", "8", "--val-fraction", "0.4",
                               "--min-val-samples-per-speaker", "2", "--pair-loss-weight", "1.0",
                               "--pair-margin", "0.3", "--pair-same-gender-fraction", "0.25",
                               "--pair-sampling-seed", "4"])
        config = captured["config"]
        self.assertEqual((config.pair_loss_weight, config.pair_margin, config.pair_same_gender_fraction,
                          config.pair_sampling_seed), (1.0, 0.3, 0.25, 4))


if __name__ == "__main__":
    unittest.main()
