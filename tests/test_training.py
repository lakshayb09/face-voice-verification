"""Split, model and training tests on tiny synthetic data, on CPU unless noted."""

import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from flag2027 import train as train_module
from flag2027.config import TrainConfig, resolve_device
from flag2027.data import TrainingSet
from flag2027.model import FOP, match_scores, orthogonal_projection_loss
from flag2027.paths import DatasetPaths
from flag2027.protocol import FACE_DIM, VOICE_DIM
from flag2027.splits import (
    SpeakerSplit,
    build_local_pairs,
    contiguous_targets,
    speaker_disjoint_split,
    split_rows,
)
from flag2027.train import (
    BEST_CHECKPOINT,
    LAST_CHECKPOINT,
    METRICS_FILE,
    RUN_INFO_FILE,
    load_checkpoint,
    prepare,
    run_training,
)

CPU = torch.device("cpu")


def make_speakers(n_per_gender=10, samples=30):
    speakers = [f"f{i:02d}" for i in range(n_per_gender)] + [f"m{i:02d}" for i in range(n_per_gender)]
    genders = {s: s[0] for s in speakers}
    return np.repeat(np.array(speakers), samples), genders


def make_training_set(samples=12, face_dim=16, voice_dim=8):
    speaker_ids, genders = make_speakers(n_per_gender=5, samples=samples)
    speakers = sorted(genders)
    # Supplied indices are deliberately out of order, as in the real list.
    supplied = {s: 90 - 2 * i for i, s in enumerate(speakers)}
    rng = np.random.default_rng(0)
    face_centres = {s: rng.normal(size=face_dim) for s in speakers}
    voice_centres = {s: rng.normal(size=voice_dim) for s in speakers}
    face = np.stack([face_centres[s] + 0.1 * rng.normal(size=face_dim) for s in speaker_ids])
    voice = np.stack([voice_centres[s] + 0.1 * rng.normal(size=voice_dim) for s in speaker_ids])
    return TrainingSet(
        face=face.astype(np.float32),
        voice=voice.astype(np.float32),
        class_index=np.array([supplied[s] for s in speaker_ids], dtype=np.int64),
        speaker_ids=speaker_ids,
        keys=tuple(str(i) for i in range(len(speaker_ids))),
    ), genders


def tiny_config(**overrides):
    values = dict(face_dim=16, voice_dim=8, dim_embed=8, mid_att_dim=8, batch_size=8, eval_batch_size=16,
                  learning_rate=1e-3, val_fraction=0.4, min_val_samples_per_speaker=2, max_epochs=2,
                  patience=100)
    values.update(overrides)
    return TrainConfig(**values)


class SplitTests(unittest.TestCase):
    def test_no_speaker_is_on_both_sides(self):
        ids, genders = make_speakers()
        split = speaker_disjoint_split(ids, genders, 0.2, seed=1)
        self.assertEqual(set(split.train_speakers) & set(split.val_speakers), set())
        self.assertEqual(set(split.train_speakers) | set(split.val_speakers), set(genders))
        train_rows, val_rows = split_rows(ids, split)
        self.assertEqual(set(ids[train_rows]) & set(ids[val_rows]), set())
        self.assertEqual(train_rows.size + val_rows.size, ids.size)

    def test_leaking_split_is_refused(self):
        ids, _ = make_speakers(n_per_gender=2, samples=1)
        with self.assertRaisesRegex(ValueError, "leakage"):
            split_rows(ids, SpeakerSplit(("f00", "f01", "m00"), ("m00", "m01")))

    def test_incomplete_split_is_refused(self):
        ids, _ = make_speakers(n_per_gender=2, samples=1)
        with self.assertRaisesRegex(ValueError, "neither"):
            split_rows(ids, SpeakerSplit(("f00",), ("m00",)))

    def test_seed_reproducibility_and_variation(self):
        ids, genders = make_speakers()
        self.assertEqual(speaker_disjoint_split(ids, genders, 0.2, seed=5),
                         speaker_disjoint_split(ids, genders, 0.2, seed=5))
        results = {speaker_disjoint_split(ids, genders, 0.2, seed=s).val_speakers for s in range(10)}
        self.assertGreater(len(results), 1)

    def test_both_genders_are_in_validation(self):
        ids, genders = make_speakers()
        split = speaker_disjoint_split(ids, genders, 0.2, seed=1)
        self.assertEqual(sum(genders[s] == "f" for s in split.val_speakers), 2)
        self.assertEqual(sum(genders[s] == "m" for s in split.val_speakers), 2)

    def test_speakers_with_few_samples_stay_in_training(self):
        ids, genders = make_speakers()
        ids = ids[~((ids == "f00") & (np.arange(ids.size) % 30 > 1))]
        for seed in range(20):
            split = speaker_disjoint_split(ids, genders, 0.2, seed=seed, min_val_samples=20)
            self.assertNotIn("f00", split.val_speakers)

    def test_too_few_validation_speakers_is_refused(self):
        ids, genders = make_speakers(n_per_gender=3)
        with self.assertRaises(ValueError):
            speaker_disjoint_split(ids, genders, 0.2, seed=1)

    def test_missing_gender_metadata_is_refused(self):
        ids, genders = make_speakers()
        del genders["f00"]
        with self.assertRaisesRegex(ValueError, "gender metadata"):
            speaker_disjoint_split(ids, genders, 0.2, seed=1)

    def test_contiguous_targets_keep_a_recorded_mapping(self):
        targets, mapping = contiguous_targets(np.array([61, 58, 61, 9]))
        self.assertEqual(targets.tolist(), [2, 1, 2, 0])
        self.assertEqual(mapping, {9: 0, 58: 1, 61: 2})


class LocalPairTests(unittest.TestCase):
    def setUp(self):
        self.ids, self.genders = make_speakers(n_per_gender=3, samples=5)

    def test_labels_match_identities_and_are_balanced(self):
        pairs = build_local_pairs(self.ids, self.genders, seed=1, same_gender_negatives=False)
        same = self.ids[pairs.voice_rows] == self.ids[pairs.face_rows]
        self.assertTrue(np.array_equal(same, pairs.labels == 1))
        self.assertEqual(int(pairs.labels.sum()), self.ids.size)
        self.assertEqual(pairs.labels.size, 2 * self.ids.size)

    def test_gender_constrained_negatives_share_the_voice_gender(self):
        pairs = build_local_pairs(self.ids, self.genders, seed=1, same_gender_negatives=True)
        negative = pairs.labels == 0
        voice_gender = [self.genders[s] for s in self.ids[pairs.voice_rows[negative]]]
        face_gender = [self.genders[s] for s in self.ids[pairs.face_rows[negative]]]
        self.assertEqual(voice_gender, face_gender)

    def test_standard_negatives_can_cross_gender(self):
        pairs = build_local_pairs(self.ids, self.genders, seed=1, same_gender_negatives=False)
        negative = pairs.labels == 0
        voice_gender = np.array([self.genders[s] for s in self.ids[pairs.voice_rows[negative]]])
        face_gender = np.array([self.genders[s] for s in self.ids[pairs.face_rows[negative]]])
        self.assertTrue(np.any(voice_gender != face_gender))

    def test_reproducible(self):
        first = build_local_pairs(self.ids, self.genders, seed=3, same_gender_negatives=True)
        second = build_local_pairs(self.ids, self.genders, seed=3, same_gender_negatives=True)
        self.assertTrue(np.array_equal(first.face_rows, second.face_rows))

    def test_unavailable_negative_is_refused(self):
        ids = np.array(["f00", "m00"])
        with self.assertRaises(ValueError):
            build_local_pairs(ids, {"f00": "f", "m00": "m"}, seed=1, same_gender_negatives=True)


class ModelTests(unittest.TestCase):
    def test_real_feature_dimensions_are_compatible(self):
        for fusion in ("gated", "linear"):
            model = FOP(FACE_DIM, VOICE_DIM, 70, fusion=fusion)
            fused, logits, face, voice = model(torch.rand(4, FACE_DIM), torch.rand(4, VOICE_DIM))
            self.assertEqual(fused.shape, (4, 128))
            self.assertEqual(logits.shape, (4, 70))
            self.assertEqual(face.shape, (4, 128))
            self.assertEqual(voice.shape, (4, 128))

    def test_model_dimensions_are_configurable(self):
        model = FOP(FACE_DIM, VOICE_DIM, 56, dim_embed=64, mid_att_dim=32)
        fused, logits, _, _ = model(torch.rand(2, FACE_DIM), torch.rand(2, VOICE_DIM))
        self.assertEqual((fused.shape[1], logits.shape[1]), (64, 56))

    def test_a_new_model_stays_on_cpu(self):
        self.assertEqual({p.device.type for p in FOP(8, 4, 3).parameters()}, {"cpu"})

    @unittest.skip("Needs retrieval_model.py from the organisers' repository.")
    def test_matches_original_baseline_model(self):
        from retrieval_model import FOP as OriginalFOP  # Has no import side effects.

        args = argparse.Namespace(dim_embed=16, fusion="gated", cuda=True)
        original = OriginalFOP(args, FACE_DIM, VOICE_DIM, 70).eval()
        model = FOP(FACE_DIM, VOICE_DIM, 70, dim_embed=16).cuda().eval()
        self.assertEqual(list(original.state_dict()), list(model.state_dict()))
        model.load_state_dict(original.state_dict())
        face, voice = torch.rand(8, FACE_DIM).cuda(), torch.rand(8, VOICE_DIM).cuda()
        with torch.no_grad():
            (o_fused, o_logits), o_face, o_voice = original(face, voice)
            fused, logits, face_out, voice_out = model(face, voice)
        for expected, actual in ((o_fused, fused), (o_logits, logits), (o_face, face_out), (o_voice, voice_out)):
            self.assertTrue(torch.equal(expected, actual))


class LossAndScoreTests(unittest.TestCase):
    def test_opl_hand_computed_ideal_case(self):
        # Same-class rows are identical (cosine 1) and other-class rows orthogonal (cosine 0).
        features = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        loss = orthogonal_projection_loss(features, torch.tensor([0, 0, 1, 1]))
        self.assertAlmostEqual(loss.item(), 0.0, places=4)

    def test_opl_hand_computed_worst_case(self):
        # All rows identical: the positive term is 0 and the negative term is 0.7 * 1.
        features = torch.ones(4, 2)
        loss = orthogonal_projection_loss(features, torch.tensor([0, 0, 1, 1]))
        self.assertAlmostEqual(loss.item(), 0.7, places=4)

    def test_higher_score_means_closer(self):
        face = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        voice = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        scores = match_scores(face, voice)
        self.assertGreater(scores[0].item(), scores[1].item())
        self.assertAlmostEqual(scores[0].item(), 0.0)


class ConfigTests(unittest.TestCase):
    def test_invalid_values_are_rejected(self):
        for overrides in ({"batch_size": 1}, {"fusion": "x"}, {"feature_normalization": "x"}, {"val_fraction": 1.5}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                TrainConfig(**overrides)

    def test_round_trip_and_unknown_field(self):
        config = TrainConfig(batch_size=64)
        self.assertEqual(TrainConfig.from_dict(config.to_dict()), config)
        with self.assertRaises(ValueError):
            TrainConfig.from_dict({"not_a_field": 1})

    def test_device_selection(self):
        self.assertEqual(resolve_device("cpu"), CPU)
        with mock.patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(resolve_device("auto"), CPU)
            with self.assertRaises(RuntimeError):
                resolve_device("cuda")


class TrainingLoopTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.training, self.genders = make_training_set()

    def run_loop(self, name, config, resume=False):
        prepared = prepare(self.training, self.genders, config)
        return run_training(prepared, config, self.dir / name, CPU, resume=resume)

    def test_prepare_keeps_speakers_apart_and_remaps_classes(self):
        prepared = prepare(self.training, self.genders, tiny_config())
        self.assertEqual(set(prepared.train_speakers) & set(prepared.val_speakers), set())
        self.assertEqual(sorted(set(prepared.train_targets.tolist())), list(range(len(prepared.train_speakers))))
        self.assertTrue(all(value >= 72 for value in prepared.class_mapping))

    def test_outputs_and_metrics_are_written(self):
        summary = self.run_loop("a", tiny_config())
        run_dir = self.dir / "a"
        self.assertTrue((run_dir / LAST_CHECKPOINT).exists())
        self.assertTrue((run_dir / BEST_CHECKPOINT).exists())
        self.assertEqual(json.loads((run_dir / "config.json").read_text())["batch_size"], 8)
        rows = [json.loads(line) for line in (run_dir / METRICS_FILE).read_text().splitlines()]
        self.assertEqual([row["epoch"] for row in rows], [1, 2])
        for name in ("train_loss", "train_ce_loss", "train_opl_loss", "train_accuracy",
                     "local_standard_english_eer_percent", "local_gender_english_eer_percent",
                     "selection_eer_percent"):
            self.assertIn(name, rows[0])
        self.assertEqual(summary["last_epoch"], 2)

    def test_run_info_records_the_device_and_completion(self):
        self.run_loop("a", tiny_config())
        info = json.loads((self.dir / "a" / RUN_INFO_FILE).read_text())
        self.assertEqual(info["device"], "cpu")
        self.assertTrue(info["completed"])
        self.assertFalse(info["resumed"])
        self.assertGreater(info["runtime_seconds"], 0.0)
        self.assertEqual(info["torch_version"], torch.__version__)

    def test_same_seed_is_reproducible(self):
        self.run_loop("a", tiny_config())
        self.run_loop("b", tiny_config())
        first, second = load_checkpoint(self.dir / "a" / LAST_CHECKPOINT, CPU), load_checkpoint(self.dir / "b" / LAST_CHECKPOINT, CPU)
        for name, value in first["model"].items():
            self.assertTrue(torch.equal(value, second["model"][name]), name)

    def test_different_seed_differs(self):
        self.run_loop("a", tiny_config())
        self.run_loop("b", tiny_config(seed=2))
        first, second = load_checkpoint(self.dir / "a" / LAST_CHECKPOINT, CPU), load_checkpoint(self.dir / "b" / LAST_CHECKPOINT, CPU)
        self.assertFalse(torch.equal(first["model"]["logits_layer.weight"], second["model"]["logits_layer.weight"]))

    def test_checkpoint_round_trip_restores_weights(self):
        self.run_loop("a", tiny_config())
        state = load_checkpoint(self.dir / "a" / LAST_CHECKPOINT, CPU)
        config = TrainConfig.from_dict(state["config"])
        model = train_module.build_model(config, len(state["class_mapping"]), CPU)
        model.load_state_dict(state["model"])
        self.assertTrue(torch.equal(model.logits_layer.weight, state["model"]["logits_layer.weight"]))
        self.assertEqual(state["epoch"], 2)
        self.assertEqual(set(state["train_speakers"]) & set(state["val_speakers"]), set())

    def test_resume_equals_an_uninterrupted_run(self):
        self.run_loop("full", tiny_config(max_epochs=4))
        # Different max_epochs would be a different config, so stop the run after epoch 2 instead.
        real = train_module.train_one_epoch
        calls = {"n": 0}

        class Interrupt(Exception):
            pass

        def stop_at_third(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 3:
                raise Interrupt
            return real(*args, **kwargs)

        with mock.patch.object(train_module, "train_one_epoch", stop_at_third):
            with self.assertRaises(Interrupt):
                self.run_loop("resumed", tiny_config(max_epochs=4))
        self.run_loop("resumed", tiny_config(max_epochs=4), resume=True)
        full = load_checkpoint(self.dir / "full" / LAST_CHECKPOINT, CPU)
        resumed = load_checkpoint(self.dir / "resumed" / LAST_CHECKPOINT, CPU)
        self.assertEqual(resumed["epoch"], 4)
        for name, value in full["model"].items():
            self.assertTrue(torch.equal(value, resumed["model"][name]), name)

    def test_existing_run_is_not_overwritten(self):
        self.run_loop("a", tiny_config())
        with self.assertRaises(FileExistsError):
            self.run_loop("a", tiny_config())

    def test_resume_refuses_a_changed_config(self):
        self.run_loop("a", tiny_config())
        with self.assertRaisesRegex(ValueError, "different configuration"):
            self.run_loop("a", tiny_config(alpha=9.0), resume=True)

    def test_early_stopping(self):
        summary = self.run_loop("a", tiny_config(max_epochs=50, patience=1, min_delta_percent=1000.0))
        self.assertTrue(summary["stopped_early"])
        self.assertEqual(summary["last_epoch"], 2)

    def test_training_reduces_loss_on_separable_data(self):
        self.run_loop("a", tiny_config(max_epochs=25))
        rows = [json.loads(line) for line in (self.dir / "a" / METRICS_FILE).read_text().splitlines()]
        self.assertLess(rows[-1]["train_loss"], rows[0]["train_loss"])

    def write_dataset_without_official_data(self) -> Path:
        root = self.dir / "dataset"
        paths = DatasetPaths(root)
        training = self.training
        paths.train_list.parent.mkdir(parents=True)
        lines = [
            f"{key} 1 voices/E/{speaker}/{i:05d}.wav faces/E/{speaker}/{i:05d}.jpg {speaker} {index}"
            for i, (key, speaker, index) in enumerate(zip(training.keys, training.speaker_ids, training.class_index))
        ]
        paths.train_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
        for path, values in ((paths.train_faces, training.face), (paths.train_voices, training.voice)):
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savetxt(path, np.column_stack([values, training.class_index]), delimiter=",", fmt="%.6g")
        paths.gender_metadata.write_text(
            "".join(f"{speaker},{gender}\n" for speaker, gender in self.genders.items()), encoding="utf-8")
        return root

    CLI_OPTIONS = ["--device", "cpu", "--face-dim", "16", "--voice-dim", "8", "--dim-embed", "8",
                   "--mid-att-dim", "8", "--batch-size", "8", "--val-fraction", "0.4",
                   "--min-val-samples-per-speaker", "2", "--max-epochs", "1"]

    def run_cli(self, root, output_dir, *options):
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            exit_code = train_module.main(
                ["--data-root", str(root), "--output-dir", str(output_dir), *self.CLI_OPTIONS, *options])
        self.assertEqual(exit_code, 0)
        return json.loads(stdout.getvalue())

    def test_cli_trains_when_no_official_data_exists(self):
        root = self.write_dataset_without_official_data()
        self.assertFalse((root / "dev_set").exists())
        summary = self.run_cli(root, self.dir / "cli")
        self.assertEqual(summary["last_epoch"], 1)
        self.assertTrue((self.dir / "cli" / LAST_CHECKPOINT).exists())

    def test_dry_run_writes_nothing(self):
        root = self.write_dataset_without_official_data()
        description = self.run_cli(root, self.dir / "dry", "--dry-run")
        self.assertEqual(description["output_shapes"]["logits"][1], description["n_train_speakers"])
        self.assertFalse((self.dir / "dry").exists())


if __name__ == "__main__":
    unittest.main()
