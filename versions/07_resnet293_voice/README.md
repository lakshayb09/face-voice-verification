# ResNet293 voice features

**Status: Experimental, not adopted**

## What it is

A1 with WeSpeaker ResNet293 voice features (256-D) instead of ECAPA-TDNN. The seed-1 gain was not replicated on seeds 2 and 3 under the preset rule, so ECAPA-TDNN was kept.

## Result

No EER on the results slides; see the logs.

## Files

- Code: `src/`
- `config/`: the exact settings of each run
- `results/`: per-epoch metrics and run details

## Training and evaluation

Its script in `src/` is **reference only**: it expects the original machine's folders and features that cannot be shared.
