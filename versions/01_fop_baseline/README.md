# FOP baseline

**Status: Reference**

## What it is

A tested re-implementation of FOP: cross-entropy + 2.0 x OPL, learning rate 1e-5, no pairwise loss.

## Result

29.81% (12 runs).

## Files

- Code: `flag2027/model.py, train.py`
- `config/`: the exact settings of each run
- `results/`: per-epoch metrics and run details

## Training and evaluation

Run from the repository root:

```bash
python -u -m flag2027.train --data-root <DATA_ROOT> --output-dir runs/fop_baseline/split1_seed1 --max-epochs 800 --patience 100 --pair-loss-weight 0 --learning-rate 1e-5 --split-seed 1 --seed 1 --pair-sampling-seed 1
python -m flag2027.verify_checkpoint --data-root <DATA_ROOT> --run-dir runs/fop_baseline/split1_seed1
```

Change `--split-seed` and `--seed` (with `--pair-sampling-seed` equal to `--seed`) for the other runs.
