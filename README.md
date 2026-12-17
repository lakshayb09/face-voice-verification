# Face and Voice-Based Identity Verification

Given one face image and one English voice recording, do they belong to the same person?
This is cross-modal **verification** (1:1 matching) on pre-extracted features.

> **Final model: A1** ([versions/02_a1_pairwise_FINAL](versions/02_a1_pairwise_FINAL)). It is the original FOP network plus a
> pairwise ranking loss on the verification distance. Every other version is a baseline, an experiment or a rejected alternative.

## Objectives

1. Represent faces and English voices as feature vectors.

2. Learn a shared space in which a person's face and voice lie close together.

3. Improve the published FOP baseline through controlled experiments.

4. Evaluate with the equal error rate (EER) on speakers never seen in training.

## How it works

```
face  -> VGGFace fc7 (4,096-D, frozen) -> face branch  -> 128-D --+
                                                                  +-> d = || tanh(z_face) - tanh(z_voice) ||
voice -> ECAPA-TDNN   (192-D, frozen)  -> voice branch -> 128-D --+       lower distance = stronger match

```

Training also uses a gated fusion layer and an identity classifier: `L = L_CE + 2.0 * L_OPL + 1.0 * L_pair`.
A1 adds `L_pair`. The rest is FOP. Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Setup

Python 3.10:

```
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

```

For a CPU-only machine, use `--index-url https://download.pytorch.org/whl/cpu`.

## Quick start: no dataset needed

```
python -m unittest discover -s tests -t .
python -m flag2027.scv_dry_run --help

```

## Train, evaluate and run inference

Training and evaluation need the dataset ([docs/DATASET.md](docs/DATASET.md)). Trained checkpoints are not included, so train one first.
Run every command from the repository root.

```
# Check the setup: one forward pass, writes nothing
python -m flag2027.train --data-root <DATA_ROOT> --output-dir runs/_dry --dry-run --pair-loss-weight 1.0

# Train the final A1 model (one of its 12 runs)
python -u -m flag2027.train --data-root <DATA_ROOT> --output-dir runs/a1/split1_seed1 --max-epochs 800 --patience 100 --pair-loss-weight 1.0 --pair-margin 0.2 --learning-rate 1e-4 --split-seed 1 --seed 1 --pair-sampling-seed 1

# Evaluate it: re-scores best.pt and compares it with its log
python -m flag2027.verify_checkpoint --data-root <DATA_ROOT> --run-dir runs/a1/split1_seed1

# Inference demo with random vectors (checks the installation; the distances mean nothing)
python inference/predict_pairs.py --checkpoint runs/a1/split1_seed1/best.pt --synthetic

# Inference on your own feature files
python inference/predict_pairs.py --checkpoint runs/a1/split1_seed1/best.pt --faces faces.npy --voices voices.npy --output distances.csv

```

The full protocol repeats training for `--split-seed` 1-4 and `--seed` 1-3, with `--pair-sampling-seed` equal to `--seed`.
Inference takes **features** (N x 4096 and N x 192, unnormalised), not images or audio.
The project fixed no decision threshold; `--threshold` lets you choose one.

## Versions

| Folder | Version | Status | 
| ----- | ----- | ----- | 
| 00 | Original FOP code (link only) | Upstream reference | 
| 01 | FOP baseline | Reference | 
| **02** | **A1: pairwise ranking loss** | **Final, retained** | 
| 03 | A2: cross-modal attention | Rejected | 
| 04 | A3: shared cosine classifier | Experimental, not adopted | 
| 05 | SCV-lite: supervised contrastive | Rejected | 
| 06 | buffalo_l face features | Rejected | 
| 07 | ResNet293 voice features | Experimental, not adopted | 
| 08 | G7.1: pair classifier | Rejected | 
| 09 | B.5: identity-weighted sampling | Rejected | 
| 10 | W1: ArcFace loss | Rejected | 
| 11 | W2: XLS-R voice features | Rejected | 
| 12 | W3: InfoNCE loss | Rejected | 

## Results

Mean local English selection EER, as reported in the [final presentation](presentation/). Lower is better.

| Model | EER (%) | Runs | 
| ----- | ----- | ----- | 
| **A1: pairwise ranking loss (final)** | **22.81** | 12 | 
| Original FOP baseline | 29.81 | 12 | 

### Per-run A1 selection EER (%)

| Run | A1 selection EER (%) | 
| ----- | ----- | 
| Split 1, seed 1 | 20.84 | 
| Split 1, seed 2 | 24.01 | 
| Split 1, seed 3 | 22.58 | 
| Split 2, seed 1 | 28.26 | 
| Split 2, seed 2 | 24.03 | 
| Split 2, seed 3 | 24.23 | 
| Split 3, seed 1 | 24.15 | 
| Split 3, seed 2 | 20.17 | 
| Split 3, seed 3 | 21.66 | 
| Split 4, seed 1 | 21.00 | 
| Split 4, seed 2 | 20.58 | 
| Split 4, seed 3 | 22.21 | 
| **Mean** | **22.81** | 

All versions and the per-split values: [docs/RESULTS.md](docs/RESULTS.md).

## Layout

```
flag2027/    shared package: data, model, losses, training, evaluation
tests/       unit tests (synthetic data only)
inference/   predict_pairs.py
versions/    one folder per version: README, config/, results/, and src/ where it has its own script
presentation/  final slides (PPTX and PDF), the source of the reported results
docs/        architecture, methodology, results, dataset, references

```

## Limitations

* English only; frozen, pre-extracted features; 70 identities with strong imbalance.

* Local validation, not an independent test and not an official FLAG 2027 score.
