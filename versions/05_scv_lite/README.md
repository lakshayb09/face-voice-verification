# SCV-lite

**Status: Rejected**

## What it is

Two PCA-initialised towers trained with a symmetric supervised contrastive loss and gender-aware batches.

## Result

34.53% (4 runs, seed 1). Worse than A1 on all 4 splits.

## Files

- Code: `flag2027/scv*.py`
- `config/`: the exact settings of each run
- `results/`: per-epoch metrics and run details

## Training and evaluation

```bash
python -m flag2027.scv_train --data-root <DATA_ROOT> --output-dir runs/scv_lite/split1_seed1 --config-json split1.json --device cuda
```

`split1.json` contains `{"split_seed": 1}`. Validation metrics are written during training.
