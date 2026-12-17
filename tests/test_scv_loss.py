"""SCV contrastive loss: numerical correctness, gradients, behaviour and edge cases."""

import math
import unittest

import torch
import torch.nn.functional as F

from flag2027.scv import (
    SCVModel,
    scv_loss,
    symmetric_contrastive_loss,
    unimodal_proxy_loss,
)
from tests.scv_fixtures import prepared, scv_config


def reference_loss(face, voice, targets, scale, face_present=None, voice_present=None):
    """Slow per-anchor loop written straight from the definition."""
    b = face.size(0)
    fp = [True] * b if face_present is None else face_present.tolist()
    vp = [True] * b if voice_present is None else voice_present.tolist()
    sim = scale * face @ voice.T

    def direction(s, anchors_present, cands_present):
        losses = []
        for i in range(b):
            if not anchors_present[i]:
                continue
            cands = [j for j in range(b) if cands_present[j]]
            pos = [j for j in cands if targets[j] == targets[i]]
            neg = [j for j in cands if targets[j] != targets[i]]
            if not pos or not neg:
                continue
            denom = torch.logsumexp(torch.stack([s[i, j] for j in cands]), dim=0)
            losses.append(-sum(s[i, j] - denom for j in pos) / len(pos))
        return torch.stack(losses).mean() if losses else None

    parts = [p for p in (direction(sim, fp, vp), direction(sim.T, vp, fp)) if p is not None]
    return torch.stack(parts).mean()


def unit(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(*shape, generator=g, dtype=torch.float64), dim=1)


class ContrastiveCorrectnessTests(unittest.TestCase):
    def test_matches_reference_with_multiple_positives(self):
        face, voice = unit(9, 5, seed=1), unit(9, 5, seed=2)
        targets = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 3])
        got = symmetric_contrastive_loss(face, voice, targets, 7.0).loss
        self.assertAlmostEqual(got.item(), reference_loss(face, voice, targets, 7.0).item(), places=10)

    def test_reduces_to_clip_infonce_with_distinct_identities(self):
        face, voice = unit(6, 4, seed=3), unit(6, 4, seed=4)
        targets = torch.arange(6)
        logits = 10.0 * face @ voice.T
        clip = 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))
        self.assertAlmostEqual(symmetric_contrastive_loss(face, voice, targets, 10.0).loss.item(), clip.item(),
                               places=10)

    def test_known_value_for_orthogonal_embeddings(self):
        # All similarities zero -> each direction is log(B) for distinct identities.
        face = torch.eye(4, dtype=torch.float64)
        voice = torch.roll(torch.eye(4, dtype=torch.float64), 1, dims=1) * 0  # all-zero similarities
        res = symmetric_contrastive_loss(face, voice, torch.arange(4), 5.0)
        self.assertAlmostEqual(res.loss.item(), math.log(4), places=12)

    def test_symmetric_under_swapping_modalities(self):
        face, voice = unit(8, 6, seed=5), unit(8, 6, seed=6)
        targets = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
        a = symmetric_contrastive_loss(face, voice, targets, 4.0).loss
        b = symmetric_contrastive_loss(voice, face, targets, 4.0).loss
        self.assertAlmostEqual(a.item(), b.item(), places=12)

    def test_invariant_to_row_permutation(self):
        face, voice = unit(8, 6, seed=7), unit(8, 6, seed=8)
        targets = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
        perm = torch.randperm(8, generator=torch.Generator().manual_seed(0))
        a = symmetric_contrastive_loss(face, voice, targets, 4.0).loss
        b = symmetric_contrastive_loss(face[perm], voice[perm], targets[perm], 4.0).loss
        self.assertAlmostEqual(a.item(), b.item(), places=12)


class ContrastiveBehaviourTests(unittest.TestCase):
    def test_aligned_beats_misaligned(self):
        targets = torch.arange(6)
        face = unit(6, 6, seed=9)
        aligned = symmetric_contrastive_loss(face, face.clone(), targets, 10.0).loss
        shuffled = symmetric_contrastive_loss(face, face[torch.tensor([1, 2, 3, 4, 5, 0])], targets, 10.0).loss
        self.assertLess(aligned.item(), shuffled.item())

    def test_gradient_pulls_positives_together_and_pushes_negatives_apart(self):
        face = unit(4, 5, seed=10).requires_grad_(True)
        voice = unit(4, 5, seed=11)
        targets = torch.tensor([0, 0, 1, 1])
        loss = symmetric_contrastive_loss(face, voice, targets, 5.0).loss
        loss.backward()
        # A small step against the gradient raises positive similarity and lowers negative similarity.
        with torch.no_grad():
            stepped = face - 0.05 * face.grad
            before, after = face @ voice.T, stepped @ voice.T
            same = targets[:, None] == targets[None, :]
            self.assertGreater((after - before)[same].mean().item(), 0)
            self.assertLess((after - before)[~same].mean().item(), 0)

    def test_gradcheck(self):
        targets = torch.tensor([0, 0, 1, 2, 2])
        face = unit(5, 3, seed=12).requires_grad_(True)
        voice = unit(5, 3, seed=13).requires_grad_(True)
        scale = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(
            lambda f, v, s: symmetric_contrastive_loss(f, v, targets, s).loss, (face, voice, scale)))

    def test_lower_temperature_sharpens(self):
        face = unit(6, 6, seed=14)
        voice = F.normalize(face + 0.3 * unit(6, 6, seed=15), dim=1)
        targets = torch.arange(6)
        hot = symmetric_contrastive_loss(face, voice, targets, 1.0).loss
        cold = symmetric_contrastive_loss(face, voice, targets, 20.0).loss
        self.assertLess(cold.item(), hot.item())


class ContrastiveEdgeCaseTests(unittest.TestCase):
    def test_single_row_gives_connected_zero(self):
        face, voice = unit(1, 4).requires_grad_(True), unit(1, 4, seed=1).requires_grad_(True)
        res = symmetric_contrastive_loss(face, voice, torch.tensor([0]), 5.0)
        self.assertEqual(res.loss.item(), 0.0)
        self.assertEqual((res.n_face_anchors, res.n_voice_anchors), (0, 0))
        res.loss.backward()
        self.assertTrue(torch.equal(face.grad, torch.zeros_like(face)))

    def test_one_identity_has_no_negative(self):
        face, voice = unit(4, 4), unit(4, 4, seed=1)
        res = symmetric_contrastive_loss(face, voice, torch.zeros(4, dtype=torch.long), 5.0)
        self.assertEqual(res.loss.item(), 0.0)

    def test_two_rows_two_identities(self):
        face, voice = unit(2, 4), unit(2, 4, seed=1)
        targets = torch.tensor([0, 1])
        self.assertAlmostEqual(symmetric_contrastive_loss(face, voice, targets, 2.0).loss.item(),
                               reference_loss(face, voice, targets, 2.0).item(), places=12)

    def test_missing_modality_masks_match_reference(self):
        face, voice = unit(8, 5, seed=16), unit(8, 5, seed=17)
        targets = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
        fp = torch.tensor([1, 1, 0, 1, 1, 1, 0, 1], dtype=torch.bool)
        vp = torch.tensor([1, 0, 1, 1, 1, 0, 1, 1], dtype=torch.bool)
        got = symmetric_contrastive_loss(face, voice, targets, 6.0, fp, vp)
        self.assertAlmostEqual(got.loss.item(), reference_loss(face, voice, targets, 6.0, fp, vp).item(), places=10)

    def test_missing_rows_receive_no_gradient(self):
        face = unit(6, 4, seed=18).requires_grad_(True)
        voice = unit(6, 4, seed=19).requires_grad_(True)
        fp = torch.tensor([1, 1, 1, 1, 1, 0], dtype=torch.bool)
        symmetric_contrastive_loss(face, voice, torch.tensor([0, 0, 1, 1, 2, 2]), 5.0, fp, None).loss.backward()
        self.assertTrue(torch.equal(face.grad[5], torch.zeros(4, dtype=torch.float64)))
        self.assertGreater(face.grad[:5].abs().sum().item(), 0)

    def test_all_voices_missing_is_connected_zero(self):
        face, voice = unit(4, 4).requires_grad_(True), unit(4, 4, seed=1)
        res = symmetric_contrastive_loss(face, voice, torch.arange(4), 5.0, None, torch.zeros(4, dtype=torch.bool))
        self.assertEqual(res.loss.item(), 0.0)
        res.loss.backward()

    def test_rejects_bad_shapes(self):
        with self.assertRaises(ValueError):
            symmetric_contrastive_loss(unit(3, 4), unit(4, 4), torch.arange(3), 1.0)
        with self.assertRaises(ValueError):
            symmetric_contrastive_loss(unit(3, 4), unit(3, 4), torch.arange(4), 1.0)


class FullObjectiveTests(unittest.TestCase):
    def test_weights_combine_terms(self):
        config, data, model = prepared()
        model.eval()  # no dropout, so the three evaluations see identical embeddings
        rows = torch.arange(12)
        args = (data.train_face[rows], data.train_voice[rows], data.train_targets[rows])
        both, s_both = scv_loss(model, *args, scv_config(contrastive_weight=2.0, unimodal_weight=0.5))
        self.assertAlmostEqual(both.item(), 2.0 * s_both["con_loss"] + 0.5 * s_both["uni_loss"], places=5)
        con_only, s_con = scv_loss(model, *args, scv_config(unimodal_weight=0.0))
        self.assertNotIn("uni_loss", s_con)
        self.assertAlmostEqual(con_only.item(), s_con["con_loss"], places=6)

    def test_unimodal_loss_value(self):
        emb = unit(4, 3)
        protos = unit(2, 3, seed=1)
        targets = torch.tensor([0, 1, 1, 0])
        expected = F.cross_entropy(5.0 * emb @ protos.T, targets)
        self.assertAlmostEqual(unimodal_proxy_loss(emb, protos, targets, 5.0).item(), expected.item(), places=10)

    def test_every_trainable_parameter_receives_gradient(self):
        config, data, model = prepared()
        model.train()
        rows = torch.arange(24)
        loss, _ = scv_loss(model, data.train_face[rows], data.train_voice[rows], data.train_targets[rows], config)
        loss.backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        self.assertNotEqual(model.log_inv_temperature.grad.item(), 0.0)

    def test_fixed_temperature_is_not_a_parameter(self):
        config = scv_config(learn_temperature=False)
        model = SCVModel(config, 4)
        self.assertNotIn("log_inv_temperature", dict(model.named_parameters()))
        self.assertAlmostEqual(model.temperature, config.temperature_init, places=6)

    def test_temperature_is_clamped(self):
        config = scv_config(temperature_min=0.05, temperature_init=0.1, temperature_max=0.5)
        model = SCVModel(config, 4)
        with torch.no_grad():
            model.log_inv_temperature.fill_(100.0)
        self.assertAlmostEqual(model.temperature, 0.05, places=6)
        with torch.no_grad():
            model.log_inv_temperature.fill_(-100.0)
        self.assertAlmostEqual(model.temperature, 0.5, places=6)

    def test_config_rejects_bad_values(self):
        for bad in (dict(temperature_init=0.0), dict(contrastive_weight=-1.0),
                    dict(contrastive_weight=0.0, unimodal_weight=0.0), dict(identities_per_batch=1),
                    dict(same_gender_batch_fraction=1.5), dict(selection_window=10, max_epochs=4),
                    dict(face_pca_dim=100)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                scv_config(**bad)


if __name__ == "__main__":
    unittest.main()
