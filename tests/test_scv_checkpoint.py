"""SCV checkpoints: save/load equivalence, optimiser and RNG restoration, metadata, resume."""

import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from flag2027.scv_checkpoint import (
    CHECKPOINT_FORMAT,
    CheckpointMismatchError,
    build_checkpoint,
    capture_rng_state,
    check_compatible,
    load_checkpoint,
    restore_rng_state,
    restore_training_state,
    save_checkpoint,
)
from flag2027.scv_config import SCVConfig
from flag2027.scv_train import (
    BEST_CHECKPOINT,
    LAST_CHECKPOINT,
    METRICS_FILE,
    build_model,
    build_optimizer,
    build_sampler,
    build_scheduler,
    run_scv_training,
    train_one_epoch,
)
from tests.scv_fixtures import CPU, prepared, scv_config


def draws():
    return (random.random(), float(np.random.rand()), torch.rand(3).tolist(),
            torch.rand(2, device="cuda").tolist() if torch.cuda.is_available() else None)


def trained_state(epochs=2):
    config, data, model = prepared()
    optimizer, scheduler, sampler = build_optimizer(model, config), None, build_sampler(data, config)
    scheduler = build_scheduler(optimizer, config)
    for _ in range(epochs):
        train_one_epoch(model, optimizer, sampler, data, config, CPU)
        scheduler.step()
    return config, data, model, optimizer, scheduler, sampler


class RngTests(unittest.TestCase):
    def test_capture_restore_reproduces_all_streams(self):
        random.seed(1), np.random.seed(1), torch.manual_seed(1)
        np.random.randn()  # leave a cached gaussian in the legacy numpy state
        state = capture_rng_state()
        first = draws()
        random.seed(99), np.random.seed(99), torch.manual_seed(99)
        restore_rng_state(state)
        self.assertEqual(draws(), first)

    def test_rng_survives_weights_only_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            torch.manual_seed(5), np.random.seed(5), random.seed(5)
            save_checkpoint(Path(tmp) / "rng.pt", {"format": CHECKPOINT_FORMAT, "rng": capture_rng_state()})
            first = draws()
            restore_rng_state(load_checkpoint(Path(tmp) / "rng.pt")["rng"])
            self.assertEqual(draws(), first)


class SaveLoadTests(unittest.TestCase):
    def test_model_optimizer_scheduler_sampler_round_trip(self):
        config, data, model, optimizer, scheduler, sampler = trained_state()
        state = build_checkpoint(model=model, optimizer=optimizer, scheduler=scheduler, sampler=sampler,
                                 config=config, data=data, epoch=2, val_metrics={"x": 1.0}, history=[{"epoch": 1}],
                                 best={"epoch": 1, "windowed_selection_eer_percent": 12.5, "selection_window": 2},
                                 since_improved=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.pt"
            save_checkpoint(path, state)
            self.assertFalse((Path(tmp) / "c.pt.tmp").exists())
            loaded = load_checkpoint(path)

        model2 = build_model(config, None, len(data.class_mapping), CPU)
        optimizer2 = build_optimizer(model2, config)
        scheduler2 = build_scheduler(optimizer2, config)
        sampler2 = build_sampler(data, config)
        restore_training_state(loaded, model=model2, optimizer=optimizer2, scheduler=scheduler2, sampler=sampler2)

        for (n1, t1), (n2, t2) in zip(model.state_dict().items(), model2.state_dict().items()):
            self.assertEqual(n1, n2)
            self.assertTrue(torch.equal(t1, t2), n1)
        self.assertTrue(model2.is_fitted)
        s1, s2 = optimizer.state_dict(), optimizer2.state_dict()
        self.assertEqual(s1["param_groups"], s2["param_groups"])
        for k in s1["state"]:
            for name in ("exp_avg", "exp_avg_sq", "step"):
                self.assertTrue(torch.equal(torch.as_tensor(s1["state"][k][name]),
                                            torch.as_tensor(s2["state"][k][name])))
        self.assertEqual(scheduler.state_dict()["last_epoch"], scheduler2.state_dict()["last_epoch"])
        self.assertEqual([b.rows.tolist() for b in sampler.epoch()], [b.rows.tolist() for b in sampler2.epoch()])

        model.eval(), model2.eval()
        f, v = data.val_face[:5], data.val_voice[:5]
        self.assertTrue(torch.equal(model.score_pairs(f, v), model2.score_pairs(f, v)))

    def test_metadata_fields(self):
        config, data, model, optimizer, scheduler, sampler = trained_state(1)
        best = {"epoch": 1, "windowed_selection_eer_percent": 30.0, "selection_window": 2}
        state = build_checkpoint(model=model, optimizer=optimizer, scheduler=scheduler, sampler=sampler,
                                 config=config, data=data, epoch=1, val_metrics={"selection_eer_percent": 30.0},
                                 history=[{"epoch": 1}], best=best, since_improved=0)
        for key in ("format", "epoch", "config", "class_mapping", "train_speakers", "val_speakers", "gender_codes",
                    "model", "optimizer", "scheduler", "sampler", "rng", "val_metrics", "history", "best",
                    "since_improved", "versions", "saved_utc"):
            self.assertIn(key, state)
        self.assertEqual(set(state["rng"]), {"python", "numpy", "torch_cpu", "torch_cuda"})
        self.assertEqual(SCVConfig.from_dict(state["config"]), config)
        self.assertIn("selection_rule", state["best"])
        self.assertEqual(state["best"]["epoch"], 1)

    def test_numpy_typed_metadata_still_loads_weights_only(self):
        # Regression: numpy string gender labels and numpy float metrics once made checkpoints unloadable.
        from flag2027.scv_data import prepare_scv_data
        from tests.scv_fixtures import synthetic_training

        training, genders = synthetic_training()
        config = scv_config()
        data = prepare_scv_data(training, {k: np.str_(v) for k, v in genders.items()}, config)
        model = build_model(config, data, len(data.class_mapping), CPU)
        optimizer = build_optimizer(model, config)
        state = build_checkpoint(model=model, optimizer=optimizer, scheduler=build_scheduler(optimizer, config),
                                 sampler=build_sampler(data, config), config=config, data=data, epoch=1,
                                 val_metrics={"x": np.float64(1.5)}, history=[{"e": np.int64(1)}],
                                 best={"epoch": np.int64(1)}, since_improved=0)
        with tempfile.TemporaryDirectory() as tmp:
            save_checkpoint(Path(tmp) / "c.pt", state)
            loaded = load_checkpoint(Path(tmp) / "c.pt")
        self.assertEqual(loaded["gender_codes"], {"f": 0, "m": 1})
        self.assertEqual(loaded["val_metrics"], {"x": 1.5})

    def test_rejects_foreign_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            torch.save({"model": {}}, Path(tmp) / "x.pt")
            with self.assertRaises(CheckpointMismatchError):
                load_checkpoint(Path(tmp) / "x.pt")

    def test_compatibility_checks(self):
        config, data, model, optimizer, scheduler, sampler = trained_state(1)
        state = build_checkpoint(model=model, optimizer=optimizer, scheduler=scheduler, sampler=sampler,
                                 config=config, data=data, epoch=1, val_metrics={}, history=[], best={},
                                 since_improved=0)
        check_compatible(state, config, data)
        with self.assertRaises(CheckpointMismatchError):
            check_compatible(state, scv_config(learning_rate=5e-3), data)
        bad = dict(state, val_speakers=state["val_speakers"][:-1])
        with self.assertRaises(CheckpointMismatchError):
            check_compatible(bad, config, data)


class ResumeTests(unittest.TestCase):
    def test_resume_is_bit_identical_to_uninterrupted(self):
        config, data, _ = prepared(scv_config(max_epochs=4))
        with tempfile.TemporaryDirectory() as tmp:
            straight, split = Path(tmp) / "straight", Path(tmp) / "split"
            run_scv_training(data, config, straight, CPU)
            run_scv_training(data, config, split, CPU, stop_after_epoch=2)
            # Scramble every global stream: resume must restore them from the checkpoint.
            random.seed(123), np.random.seed(123), torch.manual_seed(123)
            run_scv_training(data, config, split, CPU, resume=True)
            a = load_checkpoint(straight / LAST_CHECKPOINT)
            b = load_checkpoint(split / LAST_CHECKPOINT)
            for name in a["model"]:
                self.assertTrue(torch.equal(a["model"][name], b["model"][name]), name)
            ma = [json.loads(l) for l in (straight / METRICS_FILE).read_text().splitlines()]
            mb = [json.loads(l) for l in (split / METRICS_FILE).read_text().splitlines()]
            self.assertEqual(ma, mb)

    def test_refuses_to_overwrite_existing_run(self):
        config, data, _ = prepared(scv_config(max_epochs=2, selection_window=1))
        with tempfile.TemporaryDirectory() as tmp:
            run_scv_training(data, config, Path(tmp), CPU)
            before = (Path(tmp) / LAST_CHECKPOINT).read_bytes()
            with self.assertRaises(FileExistsError):
                run_scv_training(data, config, Path(tmp), CPU)
            self.assertEqual(before, (Path(tmp) / LAST_CHECKPOINT).read_bytes())

    def test_best_checkpoint_matches_windowed_minimum(self):
        config, data, _ = prepared(scv_config(max_epochs=5, selection_window=2))
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_scv_training(data, config, Path(tmp), CPU)
            history = [json.loads(l) for l in (Path(tmp) / METRICS_FILE).read_text().splitlines()]
            self.assertIsNone(history[0]["windowed_selection_eer_percent"])  # partial window not eligible
            windowed = [h["windowed_selection_eer_percent"] for h in history[1:]]
            for i, h in enumerate(history[1:], start=2):
                expected = np.mean([history[i - 2]["selection_eer_percent"], history[i - 1]["selection_eer_percent"]])
                self.assertAlmostEqual(h["windowed_selection_eer_percent"], expected, places=10)
            best_epoch = 2 + int(np.argmin(windowed))
            best = load_checkpoint(Path(tmp) / BEST_CHECKPOINT)
            self.assertEqual(best["epoch"], best_epoch)
            self.assertEqual(best["best"]["epoch"], best_epoch)
            self.assertEqual(summary["best"]["epoch"], best_epoch)
            self.assertAlmostEqual(best["best"]["windowed_selection_eer_percent"], min(windowed), places=10)


if __name__ == "__main__":
    unittest.main()
