"""D1.2 Phase 3 -- B.5 identity-weighted sampling: external wrapper (no repository source edits).

Implements PREREGISTRATION_D1_2_B5.md exactly. Nothing runs on import. Every executing subcommand requires
--execution-approved (to be passed only after the user's explicit approval for that specific step), verifies the
pre-registration hash and all pinned files, and refuses to overwrite existing outputs.

Subcommands
  gate-c   --execution-approved                     in-memory B.5 distribution gate (no model)
  gate-a   --execution-approved                     3-epoch schedule-A equivalence, split 1 seeds 1 and 2
  gate-b   --execution-approved                     full-run schedule-A equivalence, split 1 seed 1 (fail-closed)
  train    --split S --seed M --execution-approved  one B.5 treatment run (requires gates C, A, B recorded PASS)
  evaluate --execution-approved                     24-checkpoint evaluation + pre-registered criteria

Run with: python -B -u d1_2_b5_wrapper.py <subcommand> ...
"""
from __future__ import annotations

import __future__ as _future
import argparse
import collections
import contextlib
import difflib
import hashlib
import importlib.util
import inspect
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.dont_write_bytecode = True

# ------------------------------------------------------------------------------------------------ paths and pins
REPO = Path(r"<PROJECT_ROOT>")
DATA_ROOT = Path(r"D:\FLAG2027")
WORK = Path(r"D:\FLAG2027_work")
OUT = WORK / "runs" / "d1_2_b5_sampler"
MANIFEST = WORK / "manifests" / "train_dedup_v1" / "train_full_manifest.csv"
SUBSETS = WORK / "runs" / "g10_a1_42_identities" / "subsets.json"
G10_SCRIPT = WORK / "runs" / "g10_a1_42_identities" / "g10_a1_42.py"
PREREG = OUT / "PREREGISTRATION_D1_2_B5.md"
PREREG_SHA256 = "585d69f36956319749b2d7a4f937fa0c4586275189f69a528a41092542f5db24"
PINS = {
    REPO / "flag2027" / "train.py": "b0c9daa9a332df0807155ef960eb0fead58a3df9094d6a0a0769c35f883d811c",
    REPO / "flag2027" / "pairwise.py": "3885e2db87ca62dcefd6b6185d4236c5dfcc035309e5550735ce6025ddf3e570",
    REPO / "flag2027" / "model.py": "0a04fafdb0955594541e3ec515e2f116d0df63f902997d58af356e7651a59dfb",
    REPO / "flag2027" / "splits.py": "f7e70d17e73f46868a2956cae85f5ca393b0ad63a8fcc2f3b96f1e32375ab396",
    REPO / "flag2027" / "config.py": "213926d3ba2ebb3f39c5e8661a785084913ba97e0e65a1671900ecab5a6cc739",
    REPO / "flag2027" / "data.py": "1e338c04633b067ffb209a09a67d90edf91f5e356d507a3e8136252aef8733fe",
    REPO / "flag2027" / "evaluation.py": "b3f6afcb8902d03754793c6b129f4d20180aa56924e1a1e38b9294ef130bd7b9",
    REPO / "flag2027" / "eer.py": "102325fc87a48649582787a5e6ae34a1f36c03f4c4a00dd32ad82acf39a29248",
    REPO / "flag2027" / "paths.py": "054ec4d9f59e7b5f0ae527619f882e8d9920508ec57e763d1efc1233627b1ece",
    MANIFEST: "96b8b0d54b1b744798ff75deca63f2ac1a737f43d25717a853e989328d086aa9",
    SUBSETS: "16afd8961dcfa655540529c5936308f0c2bbbeb9047420af90a8e43d5950ab31",
    G10_SCRIPT: "43e4fd81e4888b40a475a3a14893845084e5142b3d95d8de5879204893984480",
}
SPLITS, SEEDS = (1, 2, 3, 4), (1, 2, 3)
ORIGINAL_LINE = "    permutation = torch.randperm(prepared.train_targets.size(0), generator=generator)\n"
PATCHED_LINE = "    permutation = _SCHEDULE(prepared, config, generator)\n"

GATE_A_REFS = {  # (split, seed) -> reference directory and expected SHA-256 of the 4 compared files
    (1, 1): (WORK / "runs" / "g10_a1_42_identities" / "preflight" / "equivalence_split1_56ids_3epochs", {
        "best.pt": "9024fef096fb144f361e37849c0a3fc471a33d56848c316d29a776099c4f0568",
        "last.pt": "7ea906a16609d7442fdc00d085c21ff3862a25577739f7d074ed2f8d192a6c9d",
        "metrics.jsonl": "b717265aec3c23ca807fbd3fa013b93b7d0a507443c48bc737143e4bdb2513ea",
        "config.json": "33c640c40bbb4096d36e6e5d59e2fb5617bc90c67fff0045739d24b5c8c3314a"}),
    (1, 2): (WORK / "runs" / "g10_2_a1_42_identities_seeds23" / "preflight" / "original_cli_split1_seed2_56ids_3epochs", {
        "best.pt": "218a16159a3a49a1e8c901906e769508170726992a891ce073263b5044382b27",
        "last.pt": "b55e0303c0a9b29a0eb4d315a9346342e674516b6392f3e6e908b7cc095fbdb2",
        "metrics.jsonl": "9ec78134c12576d4f52e184ba26f948ebbc62ef9c3c1d82c11ad6d085538db01",
        "config.json": "27250243d4ec785b5f18b35b84389c9b1d476843d44426d3b86db566c92c3773"}),
}
GATE_B_REF = (REPO / "runs" / "a1_pair" / "split1_seed1_w1_m0.2_lr1e-4", {
    "best.pt": "954092b931651d829fc84a4bdcc1524788eb6fb9cffe77fb4c4c250b78f0ad8b",
    "last.pt": "e79effcb7e2f12ac6bc04efad556b6f44defd9cb29418b21c42925aafd75fcb3",
    "metrics.jsonl": "18f1bd693ea2345275e532b3cca42fd5b0e644119cc3c2b83c7495f2205c3d01",
    "config.json": "c217ad8db0fe8a464cf14ca9d4d5a7d5c2915f0f52d004505d6f7104b0d55d9f"})
PHASE2_B5 = {1: (0.800, 3892.0), 2: (0.805, 3993.9), 3: (0.796, 3984.4), 4: (0.799, 3860.8)}  # face cov, uniq pairs/ep


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_pins():
    assert sha_file(PREREG) == PREREG_SHA256, "pre-registration changed"
    bad = {str(p): sha_file(p) for p, h in PINS.items() if sha_file(p) != h}
    if bad:
        raise SystemExit(f"pinned file mismatch: {bad}")


def write_new(path: Path, obj):
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ repo imports (deferred)
def _repo():
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    import numpy as np  # noqa: F401
    import torch  # noqa: F401
    import flag2027.train as train_mod
    from flag2027 import pairwise
    from flag2027.config import TrainConfig, resolve_device
    from flag2027.data import load_training_set, read_gender_metadata
    from flag2027.paths import DatasetPaths
    return train_mod, pairwise, TrainConfig, resolve_device, load_training_set, read_gender_metadata, DatasetPaths


def control_dir(s, m):
    if m == 1:
        return REPO / "runs" / "a1_pair" / f"split{s}_seed1_w1_m0.2_lr1e-4"
    return WORK / "runs" / "g6b_seed_replication" / f"ecapa_split{s}_seed{m}_lr1e-4"


def treatment_dir(s, m):
    return OUT / f"b5_split{s}_seed{m}"


class Context:
    """Data, genders, control config and the repo's own prepare() output for one (split, seed)."""

    def __init__(self, s, m, max_epochs=None):
        import csv
        import numpy as np
        train_mod, _, TrainConfig, _, load_training_set, read_gender_metadata, DatasetPaths = _repo()
        self.s, self.m = s, m
        self.cfg = TrainConfig.from_dict(json.loads((control_dir(s, m) / "config.json").read_text()))
        assert self.cfg.seed == m and self.cfg.pair_sampling_seed == m and self.cfg.split_seed == s
        if max_epochs is not None:
            self.cfg = replace(self.cfg, max_epochs=max_epochs)
        paths = DatasetPaths(DATA_ROOT)
        self.training = load_training_set(paths, self.cfg.face_dim, self.cfg.voice_dim)  # as flag2027.train.main
        self.genders = read_gender_metadata(paths.gender_metadata)
        self.prepared = train_mod.prepare(self.training, self.genders, self.cfg)
        spk = self.training.speaker_ids
        self.train_rows = np.flatnonzero(np.isin(spk, self.prepared.train_speakers))
        assert np.array_equal(self.prepared.train_face.numpy(), self.training.face[self.train_rows])
        man = list(csv.DictReader(open(MANIFEST, encoding="utf-8")))
        assert [r["key"] for r in man] == list(self.training.keys)
        self.fh = np.array([man[i]["face_sha256"] for i in self.train_rows])
        self.vh = np.array([man[i]["voice_sha256"] for i in self.train_rows])
        self.spk = spk[self.train_rows]
        self.female = np.array([self.genders[str(k)] == "f" for k in self.spk])
        sub = json.loads(SUBSETS.read_text())["splits"][str(s)]
        fp = val_fingerprint(self.prepared)
        for k, v in fp.items():
            assert sub[k] == v, f"validation fingerprint mismatch: {k}"
        self.val_fingerprint = fp


def arr_sha(*arrays):
    import numpy as np
    import torch
    h = hashlib.sha256()
    for a in arrays:
        a = a.numpy() if torch.is_tensor(a) else np.asarray(a)
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def val_fingerprint(prepared):
    return {"val_speakers": list(prepared.val_speakers), "val_features_sha256": arr_sha(prepared.val_face, prepared.val_voice),
            **{f"{k}_sha256": arr_sha(p.voice_rows, p.face_rows, p.labels) for k, p in prepared.local_pairs.items()}}


# ------------------------------------------------------------------------------------------------ schedules
class ScheduleA:
    """Original behaviour: exactly the replaced expression, consuming `generator` identically."""
    name = "A"

    def __call__(self, prepared, config, generator):
        import torch
        return torch.randperm(prepared.train_targets.size(0), generator=generator)

    def spec(self):
        return {"strategy": "A (original torch.randperm(N, generator=generator))"}


class ScheduleB5:
    """B.5: identity ~ Categorical(sqrt(n_k)); FIFO without-replacement queue per identity; final slot shuffle."""
    name = "B.5"

    def __init__(self, prepared, m):
        import torch
        t = prepared.train_targets
        self.K = int(t.max().item()) + 1
        self.rows_by_k = [torch.nonzero(t == k, as_tuple=True)[0] for k in range(self.K)]
        self.n = torch.tensor([len(r) for r in self.rows_by_k], dtype=torch.float64)
        assert int(self.n.sum().item()) == t.size(0) and (self.n > 0).all()
        self.p = self.n.sqrt() / self.n.sqrt().sum()
        self.sampler_seed = 1000 + m
        self.sg = torch.Generator().manual_seed(self.sampler_seed)
        self.queues = [collections.deque() for _ in range(self.K)]

    def __call__(self, prepared, config, generator):  # `generator` intentionally NOT consumed
        import torch
        N = prepared.train_targets.size(0)
        S = (N // config.batch_size) * config.batch_size
        draws = torch.multinomial(self.p, S, replacement=True, generator=self.sg).tolist()
        out = torch.empty(S, dtype=torch.long)
        for t, k in enumerate(draws):
            q = self.queues[k]
            if not q:
                q.extend(self.rows_by_k[k][torch.randperm(len(self.rows_by_k[k]), generator=self.sg)].tolist())
            out[t] = q.popleft()
        return out[torch.randperm(S, generator=self.sg)]

    def spec(self):
        return {"strategy": "B.5", "tau": 0.5, "sampler_seed": self.sampler_seed, "identity_index": "contiguous class target",
                "n_k": self.n.tolist(), "p_k": self.p.tolist(),
                "procedure": "multinomial(p,S,replacement,sg); FIFO queue per identity refilled with randperm(n_k,sg) in slot order; "
                             "queues persist across epochs; final randperm(S,sg) slot shuffle"}


# ------------------------------------------------------------------------------------------------ monitoring
class Monitor:
    """Read-only recorder of schedules and negatives. Draws no RNG; never changes tensors."""

    def __init__(self, ctx, out_path=None, batch_size=128):
        self.ctx, self.out_path, self.B = ctx, out_path, batch_size
        self.ep, self.perm, self.records = 0, None, []
        self.cum_neg_pairs = collections.Counter()

    def start_epoch(self, perm):
        self.flush()
        self.perm, self.b, self.ep = perm.clone(), 0, self.ep + 1
        self.bstats = {"dup": [], "female": [], "usable": [], "sg": [], "violations": 0, "consistency_fail": 0}
        self.neg_pairs = collections.Counter()
        self.neg_ids = collections.Counter()

    def on_negatives(self, targets, genders, ns):
        import numpy as np
        rows = self.perm[self.b * self.B:(self.b + 1) * self.B]
        pt = self.ctx.prepared
        if not (np.array_equal(targets.numpy(), pt.train_targets[rows].numpy())
                and np.array_equal(genders.numpy(), pt.train_genders[rows].numpy())):
            self.bstats["consistency_fail"] += 1
        r = rows.numpy(); a = r[ns.anchors.numpy()]; vj = r[ns.voice_negatives.numpy()]; fk = r[ns.face_negatives.numpy()]
        tg = pt.train_targets.numpy()
        self.bstats["violations"] += int((tg[a] == tg[vj]).sum() + (tg[a] == tg[fk]).sum())
        g = pt.train_genders.numpy()
        self.bstats["sg"].append(float(((g[vj] == g[a]).sum() + (g[fk] == g[a]).sum()) / max(2 * len(a), 1)))
        self.bstats["usable"].append(len(a) / len(r))
        self.bstats["dup"].append(len(r) - len(set(r.tolist())))
        self.bstats["female"].append(float(self.ctx.female[r].mean()))
        fh, vh, spk = self.ctx.fh, self.ctx.vh, self.ctx.spk
        for x, y, z in zip(a, vj, fk):
            self.neg_pairs[(fh[x], vh[y])] += 1; self.neg_pairs[(fh[z], vh[x])] += 1
            self.neg_ids[spk[y]] += 1; self.neg_ids[spk[z]] += 1
        self.b += 1

    def flush(self):
        if self.perm is None:
            return
        import numpy as np
        p = self.perm.numpy(); fh, vh, spk = self.ctx.fh, self.ctx.vh, self.ctx.spk
        ids, cnt = np.unique(spk[p], return_counts=True)
        rc = np.bincount(p, minlength=len(fh))
        self.cum_neg_pairs.update(self.neg_pairs)
        bs = self.bstats
        rec = {"epoch": self.ep, "perm_sha256": hashlib.sha256(np.ascontiguousarray(p.astype(np.int64)).tobytes()).hexdigest(),
               "slots": int(len(p)), "batches_seen": self.b, "identity_slots": {str(k): int(c) for k, c in zip(ids, cnt)},
               "unique_faces": int(len(set(fh[p]))), "unique_voices": int(len(set(vh[p]))),
               "unique_pairs": int(len(set(zip(fh[p], vh[p])))), "max_row_presentations": int(rc.max()),
               "dup_rows_per_batch_mean": float(np.mean(bs["dup"])) if bs["dup"] else None,
               "dup_rows_per_batch_max": int(max(bs["dup"])) if bs["dup"] else None,
               "female_share_mean": float(np.mean(bs["female"])) if bs["female"] else None,
               "female_share_min": float(min(bs["female"])) if bs["female"] else None,
               "female_share_max": float(max(bs["female"])) if bs["female"] else None,
               "neg_usable_mean": float(np.mean(bs["usable"])) if bs["usable"] else None,
               "neg_same_gender_share_mean": float(np.mean(bs["sg"])) if bs["sg"] else None,
               "neg_identity_violations": bs["violations"], "batch_consistency_failures": bs["consistency_fail"],
               "neg_distinct_pairs_epoch": len(self.neg_pairs), "neg_distinct_pairs_cumulative": len(self.cum_neg_pairs),
               "neg_identity_counts": {str(k): int(v) for k, v in self.neg_ids.items()}}
        self.records.append(rec)
        if self.out_path is not None:
            with open(self.out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        self.perm = None


# ------------------------------------------------------------------------------------------------ the patch
def build_patched_train_one_epoch(schedule, monitor):
    train_mod, pairwise, *_ = _repo()
    original = train_mod.train_one_epoch
    src = inspect.getsource(original)
    if src.count(ORIGINAL_LINE) != 1:
        raise SystemExit("original permutation line not found exactly once")
    new_src = src.replace(ORIGINAL_LINE, PATCHED_LINE)
    diff = [l for l in difflib.unified_diff(src.splitlines(), new_src.splitlines(), lineterm="", n=0)
            if l.startswith(("+", "-")) and not l.startswith(("+++", "---"))]
    if diff != ["-" + ORIGINAL_LINE.rstrip("\n"), "+" + PATCHED_LINE.rstrip("\n")]:
        raise SystemExit(f"unexpected diff: {diff}")
    original_negatives = pairwise.sample_negatives

    def recorder(targets, genders, same_gender_fraction, generator):
        ns = original_negatives(targets, genders, same_gender_fraction, generator)
        if monitor is not None:
            monitor.on_negatives(targets, genders, ns)
        return ns

    def schedule_hook(prepared, config, generator):
        perm = schedule(prepared, config, generator)
        if monitor is not None:
            monitor.start_epoch(perm)
        return perm

    g = dict(train_mod.__dict__)
    g["_SCHEDULE"] = schedule_hook
    g["sample_negatives"] = recorder
    code = compile(new_src, "<d1_2_b5 patched train_one_epoch>", "exec",
                   flags=_future.annotations.compiler_flag, dont_inherit=True)
    exec(code, g)
    info = {"original_source_sha256": hashlib.sha256(src.encode()).hexdigest(),
            "patched_source_sha256": hashlib.sha256(new_src.encode()).hexdigest(), "diff": diff}
    return g["train_one_epoch"], info


@contextlib.contextmanager
def patched(schedule, monitor):
    train_mod = _repo()[0]
    original = train_mod.train_one_epoch
    fn, info = build_patched_train_one_epoch(schedule, monitor)
    train_mod.train_one_epoch = fn
    try:
        yield info
    finally:
        train_mod.train_one_epoch = original
        if monitor is not None:
            monitor.flush()


def run_patched(ctx, schedule, out_dir: Path, sidecar=True):
    train_mod, _, _, resolve_device, *_ = _repo()
    if out_dir.exists():
        raise SystemExit(f"refusing: {out_dir} exists")
    out_dir.mkdir(parents=True)
    mon = Monitor(ctx, out_dir / "sampler_epochs.jsonl" if sidecar else None, ctx.cfg.batch_size)
    device = resolve_device("auto")
    with patched(schedule, mon) as info:
        result = train_mod.run_training(ctx.prepared, ctx.cfg, out_dir, device, resume=False)
    return result, info, mon


# ------------------------------------------------------------------------------------------------ comparisons
def compare_checkpoints(a, b):
    import torch
    A = torch.load(a, map_location="cpu", weights_only=True); B = torch.load(b, map_location="cpu", weights_only=True)
    diffs = []

    def cmp(x, y, path):
        if torch.is_tensor(x) or torch.is_tensor(y):
            if not (torch.is_tensor(x) and torch.is_tensor(y) and x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y)):
                diffs.append(path)
        elif isinstance(x, dict) and isinstance(y, dict):
            if set(x) != set(y):
                diffs.append(path + ".<keys>")
            for k in set(x) & set(y):
                cmp(x[k], y[k], f"{path}.{k}")
        elif isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
            if len(x) != len(y):
                diffs.append(path + ".<len>")
            for i, (u, v) in enumerate(zip(x, y)):
                cmp(u, v, f"{path}[{i}]")
        elif x != y:
            diffs.append(path)
    cmp(A, B, "ckpt")
    return diffs


def first_metrics_divergence(a: Path, b: Path):
    la = a.read_text().splitlines(); lb = b.read_text().splitlines()
    for i, (x, y) in enumerate(zip(la, lb)):
        if x != y:
            ja, jb = json.loads(x), json.loads(y)
            return {"line": i + 1, "keys": sorted(k for k in set(ja) | set(jb) if ja.get(k) != jb.get(k))}
    return None if len(la) == len(lb) else {"line": min(len(la), len(lb)) + 1, "keys": ["<length>"]}


def gate_passed(name):
    p = OUT / f"gate_{name}_result.json"
    return p.exists() and json.loads(p.read_text()).get("pass") is True


# ------------------------------------------------------------------------------------------------ gates
def cmd_gate_c(_):
    import numpy as np
    import torch
    _, pairwise, *_ = _repo()
    out = {"gate": "C", "started": time.strftime("%Y-%m-%d %H:%M:%S"), "cells": {}, "pass": False}
    all_ok = True
    for s in SPLITS:
        for m in SEEDS:
            ctx = Context(s, m)
            sch = ScheduleB5(ctx.prepared, m); mon = Monitor(ctx, None, ctx.cfg.batch_size)
            pg = torch.Generator().manual_seed(ctx.cfg.pair_sampling_seed)
            N = ctx.prepared.train_targets.size(0); B = ctx.cfg.batch_size; S = (N // B) * B; E = 100
            cum_k = np.zeros(sch.K); cum_rows = np.zeros(N, dtype=np.int64); budget_ok = True; c3_ok = True
            for ep in range(E):
                perm = sch(ctx.prepared, ctx.cfg, None); mon.start_epoch(perm)
                pn = perm.numpy()
                c3_ok &= bool((pn >= 0).all() and (pn < N).all())
                nb = len(pn) // B
                budget_ok &= (len(pn) == S and nb == N // B)
                for b in range(nb):
                    r = perm[b * B:(b + 1) * B]
                    ns = pairwise.sample_negatives(ctx.prepared.train_targets[r], ctx.prepared.train_genders[r],
                                                   ctx.cfg.pair_same_gender_fraction, pg)
                    mon.on_negatives(ctx.prepared.train_targets[r], ctx.prepared.train_genders[r], ns)
                np.add.at(cum_k, ctx.prepared.train_targets[perm].numpy(), 1); np.add.at(cum_rows, pn, 1)
            mon.flush()
            p = sch.p.numpy(); exp = E * S * p; sd = np.sqrt(E * S * p * (1 - p))
            c1 = bool((np.abs(cum_k - exp) <= 4 * sd).all())
            t = ctx.prepared.train_targets.numpy()
            c2 = all(int(cum_rows[t == k].max() - cum_rows[t == k].min()) <= 1 for k in range(sch.K))
            recs = mon.records
            c3 = c3_ok and all(r["batch_consistency_failures"] == 0 for r in recs)
            c4 = (all(r["neg_identity_violations"] == 0 for r in recs)
                  and all(abs(r["neg_same_gender_share_mean"] - 0.5) <= 0.02 for r in recs)
                  and all(r["neg_usable_mean"] >= 0.99 for r in recs))
            c5 = budget_ok and all(r["batches_seen"] == N // B for r in recs)
            ie = cum_k / E; ratio = float(ie.max() / ie.min())
            face_cov = float(np.mean([r["unique_faces"] for r in recs]) / len(set(ctx.fh)))
            upairs = float(np.mean([r["unique_pairs"] for r in recs]))
            fem_exp = float(sum(p[k] for k in range(sch.K) if ctx.female[t == k][0]))
            fem = float(np.mean([r["female_share_mean"] for r in recs]))
            ref_cov, ref_pairs = PHASE2_B5[s]
            c6 = (8 <= ratio <= 13 and abs(face_cov - ref_cov) <= 0.02 and abs(upairs - ref_pairs) <= 0.03 * ref_pairs
                  and abs(fem - fem_exp) <= 0.01)
            cell = {"C1_identity_4sigma": c1, "C2_queue_property": c2, "C3_rows_valid": c3, "C4_negatives": c4,
                    "C5_budget": c5, "C6_profile": c6, "identity_ratio": ratio, "face_coverage": face_cov,
                    "unique_pairs_per_epoch": upairs, "female_share": fem, "female_share_expected": fem_exp,
                    "same_gender_share_range": [min(r["neg_same_gender_share_mean"] for r in recs),
                                                max(r["neg_same_gender_share_mean"] for r in recs)],
                    "spec": sch.spec()}
            cell["pass"] = all(cell[k] for k in ("C1_identity_4sigma", "C2_queue_property", "C3_rows_valid",
                                                 "C4_negatives", "C5_budget", "C6_profile"))
            all_ok &= cell["pass"]
            out["cells"][f"{s}|{m}"] = cell
            print(s, m, "PASS" if cell["pass"] else "FAIL", {k: v for k, v in cell.items() if k != "spec"}, flush=True)
    out["pass"] = bool(all_ok)
    write_new(OUT / "gate_c_result.json", out)
    print("GATE C", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


def cmd_gate_a(_):
    if not gate_passed("c"):
        raise SystemExit("gate C not recorded PASS")
    import torch
    out = {"gate": "A", "runs": {}, "pass": False}
    all_ok = True
    for (s, m), (ref, expected) in GATE_A_REFS.items():
        ctx = Context(s, m, max_epochs=3)
        d = OUT / "gate_a" / f"split{s}_seed{m}_3ep"
        result, info, mon = run_patched(ctx, ScheduleA(), d)
        hashes = {f: sha_file(d / f) for f in expected}
        g = torch.Generator().manual_seed(m)
        recon = [hashlib.sha256(torch.randperm(ctx.prepared.train_targets.size(0), generator=g).numpy().astype("int64").tobytes()).hexdigest()
                 for _ in range(3)]
        perm_ok = [r["perm_sha256"] for r in mon.records] == recon
        neg_ok = all(r["batch_consistency_failures"] == 0 and r["neg_identity_violations"] == 0 for r in mon.records)
        tensor_diffs = {f: compare_checkpoints(d / f, ref / f) for f in ("best.pt", "last.pt")}
        ok = (all(hashes[f] == expected[f] for f in expected) and perm_ok and neg_ok and not any(tensor_diffs.values()))
        all_ok &= ok
        out["runs"][f"{s}|{m}"] = {"dir": str(d), "reference": str(ref), "hashes": hashes, "expected": expected,
                                   "byte_identical": {f: hashes[f] == expected[f] for f in expected},
                                   "tensor_diffs": tensor_diffs, "permutations_match_reconstruction": perm_ok,
                                   "negatives_consistent": neg_ok, "patch": info, "result": result, "pass": ok}
        print(s, m, "PASS" if ok else "FAIL", out["runs"][f"{s}|{m}"]["byte_identical"], flush=True)
        if not ok:
            break  # fail-closed
    out["pass"] = bool(all_ok)
    write_new(OUT / "gate_a_result.json", out)
    print("GATE A", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


def cmd_gate_b(_):
    if not (gate_passed("c") and gate_passed("a")):
        raise SystemExit("gates C and A not both recorded PASS")
    ref, expected = GATE_B_REF
    ctx = Context(1, 1)
    d = OUT / "gate_b" / "split1_seed1_full"
    result, info, mon = run_patched(ctx, ScheduleA(), d)
    hashes = {f: sha_file(d / f) for f in expected}
    ok = all(hashes[f] == expected[f] for f in expected)
    out = {"gate": "B", "dir": str(d), "reference": str(ref), "hashes": hashes, "expected": expected,
           "byte_identical": {f: hashes[f] == expected[f] for f in expected}, "result": result, "patch": info,
           "first_metrics_divergence": None if ok else first_metrics_divergence(d / "metrics.jsonl", ref / "metrics.jsonl"),
           "policy": "fail-closed: no automatic CLI rerun; no relaxation; read-only investigation only", "pass": bool(ok)}
    write_new(OUT / "gate_b_result.json", out)
    print("GATE B", "PASS" if ok else "FAIL", out["byte_identical"], out["first_metrics_divergence"])
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ treatment and evaluation
def cmd_train(a):
    if not (gate_passed("c") and gate_passed("a") and gate_passed("b")):
        raise SystemExit("gates C, A and B must all be recorded PASS")
    s, m = a.split, a.seed
    ctx = Context(s, m)
    sch = ScheduleB5(ctx.prepared, m)
    d = treatment_dir(s, m)
    if d.exists():
        raise SystemExit(f"refusing: {d} exists")
    d.mkdir(parents=True)
    import torch
    write_new(d / "sampler.json", {**sch.spec(), "split": s, "seed": m, "pair_sampling_seed": ctx.cfg.pair_sampling_seed,
                                   "control_dir": str(control_dir(s, m)), "control_config_sha256": sha_file(control_dir(s, m) / "config.json"),
                                   "validation_fingerprint": ctx.val_fingerprint, "wrapper_sha256": sha_file(Path(__file__)),
                                   "preregistration_sha256": PREREG_SHA256, "pins": {str(k): v for k, v in PINS.items()},
                                   "torch": torch.__version__, "cuda": torch.version.cuda,
                                   "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                                   "command": " ".join(sys.argv), "resume_allowed": False})
    train_mod, _, _, resolve_device, *_ = _repo()
    mon = Monitor(ctx, d / "sampler_epochs.jsonl", ctx.cfg.batch_size)
    with patched(sch, mon) as info:
        result = train_mod.run_training(ctx.prepared, ctx.cfg, d, resolve_device("auto"), resume=False)
    cfg_ok = sha_file(d / "config.json") == sha_file(control_dir(s, m) / "config.json")
    for f in ("best.pt", "last.pt"):
        (d / f"{f}.sha256").write_text(sha_file(d / f) + "\n")
    write_new(d / "run_provenance.json", {"patch": info, "result": result, "config_equals_control": cfg_ok})
    print(json.dumps({"result": result, "config_equals_control": cfg_ok}))
    return 0 if cfg_ok else 1


def cmd_evaluate(_):
    import numpy as np
    for s in SPLITS:
        for m in SEEDS:
            if not (treatment_dir(s, m) / "best.pt").exists():
                raise SystemExit(f"missing treatment run split {s} seed {m}")
    spec = importlib.util.spec_from_file_location("g10", G10_SCRIPT)
    g10 = importlib.util.module_from_spec(spec); sys.modules["g10"] = g10; spec.loader.exec_module(g10)
    training, genders = g10.load()
    runs = {"control": {}, "b5": {}}
    for s in SPLITS:
        for m in SEEDS:
            rc = g10.evaluate_one(training, genders, control_dir(s, m))
            rt = g10.evaluate_one(training, genders, treatment_dir(s, m))
            assert rc["validation_fingerprint"] == rt["validation_fingerprint"]
            assert rc["reproduction_max_abs_diff"] == 0.0 and rt["reproduction_max_abs_diff"] == 0.0
            runs["control"][f"{s}|{m}"], runs["b5"][f"{s}|{m}"] = rc, rt
            print(s, m, round(rc["selection_eer_percent"], 3), round(rt["selection_eer_percent"], 3), flush=True)
    keys = {"sel": "selection_eer_percent", "gen": "local_gender_english_eer_percent", "std": "local_standard_english_eer_percent",
            "sg_neg": "local_standard_english_same_gender_neg_eer_percent", "cg_neg": "local_standard_english_cross_gender_neg_eer_percent",
            "sg_dprime": "local_standard_english_same_gender_neg_dprime", "std_dprime": "local_standard_english_dprime",
            "gen_dprime": "local_gender_english_dprime"}
    summ = {}
    for short, k in keys.items():
        c = np.array([[runs["control"][f"{s}|{m}"][k] for m in SEEDS] for s in SPLITS])
        t = np.array([[runs["b5"][f"{s}|{m}"][k] for m in SEEDS] for s in SPLITS])
        d = t.mean(1) - c.mean(1)
        summ[short] = {"control": c.tolist(), "b5": t.tolist(), "split_delta": d.tolist(), "delta": float(d.mean()),
                       "seed_sd_control": c.std(1, ddof=1).tolist(), "seed_sd_b5": t.std(1, ddof=1).tolist()}
    D = np.array(summ["sel"]["split_delta"]); total = float(D.sum())
    loso = [float(np.delete(D, i).mean()) for i in range(4)]
    contrib = [float(-x / -total) for x in D] if total < 0 else None
    rule60 = bool(contrib is not None and max(contrib) <= 0.60)
    dg, ds = summ["gen"]["delta"], summ["std"]["delta"]; delta = float(D.mean())
    supported = (delta <= -1.0 and int((D < 0).sum()) >= 3 and all(x < 0 for x in loso) and rule60 and dg <= 0.25 and ds <= 0.5)
    rejected = (delta >= -0.3 or dg > 0.5 or int((D > 1.0).sum()) >= 2)
    outcome = "SUPPORTED" if supported else ("REJECTED" if rejected else "INCONCLUSIVE")
    out = {"preregistration_sha256": PREREG_SHA256, "label": "local English-only selection EER; not official scores",
           "runs": runs, "summary": summ,
           "criteria": {"delta": delta, "split_deltas": D.tolist(), "n_negative": int((D < 0).sum()), "loso": loso,
                        "contributions": contrib, "rule60_pass": rule60, "delta_gen": dg, "delta_std": ds,
                        "n_worse_gt_1pp": int((D > 1.0).sum()), "outcome": outcome,
                        "bcap_followup_eligible": outcome == "SUPPORTED" or (outcome == "INCONCLUSIVE" and delta <= -0.5)}}
    write_new(OUT / "d1_2_b5_evaluation.json", out)
    print(json.dumps(out["criteria"], indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gate-c", "gate-a", "gate-b", "evaluate"):
        p = sub.add_parser(name); p.add_argument("--execution-approved", action="store_true")
    t = sub.add_parser("train"); t.add_argument("--split", type=int, choices=SPLITS, required=True)
    t.add_argument("--seed", type=int, choices=SEEDS, required=True); t.add_argument("--execution-approved", action="store_true")
    a = ap.parse_args()
    if not a.execution_approved:
        raise SystemExit("refusing: --execution-approved is required (pass only after explicit user approval of this step)")
    verify_pins()
    return {"gate-c": cmd_gate_c, "gate-a": cmd_gate_a, "gate-b": cmd_gate_b, "train": cmd_train, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
