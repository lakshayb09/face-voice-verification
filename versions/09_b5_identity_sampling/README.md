# B.5: identity-weighted sampling

**Status: Rejected**

## What it is

A1 with rows sampled so that each identity is weighted by the square root of its row count. It did not meet its preset acceptance rule.

## Result

Not reported in the presentation; see the logs.

## Files

- Code: `src/d1_2_b5_wrapper.py`
- `config/`: the exact settings of each run
- `results/`: per-epoch metrics and run details

## Training and evaluation

Its script in `src/` is **reference only**: it expects the original machine's folders and features that cannot be shared.
