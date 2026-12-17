# W1: ArcFace loss

**Status: Rejected**

## What it is

A1 with an ArcFace angular-margin classifier (scale 16, margin 0.2).

## Result

32.67% (12 runs).

## Files

- Code: `src/w1_arcface_wrapper.py`
- `config/`: the exact settings of each run
- `results/`: per-epoch metrics and run details

## Training and evaluation

Its script in `src/` is **reference only**: it expects the original machine's folders and features that cannot be shared.
