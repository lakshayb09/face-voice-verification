# buffalo_l face features

**Status: Rejected**

## What it is

A1 with InsightFace buffalo_l face features instead of VGGFace. `vggface_control_*` are its matched controls.

## Result

35.87% (4 runs, seed 1). Worse than its control on all 4 splits.

## Files

- Code: `src/face_cmp.py`
- `config/`: the exact settings of each run
- `results/`: per-epoch metrics and run details

## Training and evaluation

Its script in `src/` is **reference only**: it expects the original machine's folders and features that cannot be shared.
