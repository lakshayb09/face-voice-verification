# A3: shared cosine classifier

**Status: Experimental, not adopted**

## What it is

Reduces both inputs with PCA, projects them without bias, and shares one cosine classifier between modalities. Loss variant L1 was trained at three learning rates; L0 and L2 are implemented but have no recorded runs.

## Result

Not reported in the presentation; see the logs.

## Files

- Code: `flag2027/cosine_shared.py`
- `config/`: the exact settings of each run
- `results/`: per-epoch metrics and run details

## Training and evaluation

Run from the repository root:

```bash
python -u -m flag2027.train --data-root <DATA_ROOT> --output-dir runs/a3_cosine_shared/split1_seed1 --max-epochs 800 --patience 100 --model-type cosine_shared --a3-loss L1 --learning-rate 3e-4 --split-seed 1 --seed 1 --pair-sampling-seed 1
python -m flag2027.verify_checkpoint --data-root <DATA_ROOT> --run-dir runs/a3_cosine_shared/split1_seed1
```

Change `--split-seed` and `--seed` (with `--pair-sampling-seed` equal to `--seed`) for the other runs.
