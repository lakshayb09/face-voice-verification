# W3: InfoNCE loss

**Status: Rejected**

## What it is

A1 with an added symmetric InfoNCE loss (temperature 0.1, weight 0.5).

## Result

29.60% (12 runs).

## Files

- Code: `src/w3_infonce_wrapper.py`
- `config/`: the exact settings of each run
- `results/`: per-epoch metrics and run details

## Training and evaluation

Its script in `src/` is **reference only**: it expects the original machine's folders and features that cannot be shared.
