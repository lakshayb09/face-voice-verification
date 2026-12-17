# G7.1: direct pair classifier

**Status: Rejected**

## What it is

An MLP that classifies each pair from [f, v, |f - v|, f * v].

## Result

33.94% (4 runs, seed 1). Worse than A1 on all 4 splits.

## Files

- Code: `src/g7_1_pair_mlp.py`
- `config/`: the exact settings of each run
- `results/`: per-epoch metrics and run details

## Training and evaluation

Its script in `src/` is **reference only**: it expects the original machine's folders and features that cannot be shared.

The A1, A3 and fusion constants in the script are historical references from when this experiment was run, not the reported
results. Those are in [RESULTS](../../docs/RESULTS.md).
