# A2: cross-modal attention

**Status: Rejected**

## What it is

Adds bidirectional attention between the face and voice embeddings before fusion. Keeps the pairwise loss, at learning rate 1e-5.

## Result

33.28% (4 runs, seed 1). Worse than its control on all 4 splits.

## Files

- Code: `flag2027/cross_modal.py`
- `config/`: the exact settings of each run
- `results/`: per-epoch metrics and run details

## Training and evaluation

Run from the repository root:

```bash
python -u -m flag2027.train --data-root <DATA_ROOT> --output-dir runs/a2_cross_attention/split1_seed1 --max-epochs 800 --patience 100 --model-type fop_cross --pair-loss-weight 1.0 --learning-rate 1e-5 --split-seed 1 --seed 1 --pair-sampling-seed 1
python -m flag2027.verify_checkpoint --data-root <DATA_ROOT> --run-dir runs/a2_cross_attention/split1_seed1
```

Change `--split-seed` and `--seed` (with `--pair-sampling-seed` equal to `--seed`) for the other runs.
