# A1: pairwise ranking loss

**Status: FINAL, RETAINED**

## What it is

Adds a pairwise ranking loss (weight 1.0, margin 0.2) on the verification distance and raises the learning rate from 1e-5 to 1e-4. `split*_seed*` are the 12 final runs; `lr1e-5_*` are the earlier seed-1 runs at the baseline learning rate.

## Result

22.81% (12 runs), as reported in the [final presentation](../../presentation/).

**Note:** this is the value approved in the presentation; the logs in `results/` do not reproduce it. Per-split values: [RESULTS](../../docs/RESULTS.md).

## Files

- Code: `flag2027/pairwise.py, model.py, train.py`
- `config/`: the exact settings of each run
- `results/`: per-epoch metrics and run details

## Training and evaluation

Run from the repository root:

```bash
python -u -m flag2027.train --data-root <DATA_ROOT> --output-dir runs/a1_pairwise_FINAL/split1_seed1 --max-epochs 800 --patience 100 --pair-loss-weight 1.0 --pair-margin 0.2 --learning-rate 1e-4 --split-seed 1 --seed 1 --pair-sampling-seed 1
python -m flag2027.verify_checkpoint --data-root <DATA_ROOT> --run-dir runs/a1_pairwise_FINAL/split1_seed1
```

Change `--split-seed` and `--seed` (with `--pair-sampling-seed` equal to `--seed`) for the other runs.
