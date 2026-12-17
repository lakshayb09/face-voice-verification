# W2: XLS-R voice features

**Status: Rejected**

## What it is

A1 with self-supervised XLS-R voice features (1,024-D) instead of ECAPA-TDNN.

## Result

31.08% (12 runs).

## Files

- Code: `src/w2_xlsr_wrapper.py`
- `config/`: the exact settings of each run
- `results/`: per-epoch metrics and run details

## Training and evaluation

Its script in `src/` is **reference only**: it expects the original machine's folders and features that cannot be shared.
