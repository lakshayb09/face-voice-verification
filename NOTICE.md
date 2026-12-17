# Ownership and third-party material

**No licence is granted.** Until one is added, all rights are reserved by the respective owners.

| Material | Owner | Treatment here |
| --- | --- | --- |
| FOP method (two branches, gated fusion, orthogonal projection loss) | Saeed et al., ICASSP 2022 | Cited. Their code, <https://github.com/msaadsaeed/FOP>, has no licence and is not included |
| FLAG 2027 baseline scripts | <https://github.com/SwapnilKhandoker101/FLAG_2027> | No licence, so not included |
| Dataset and pre-extracted features | FLAG 2027 organisers | Redistribution is prohibited; not included |
| Pre-trained encoders | Their authors | Not included |

`flag2027/model.py` was newly written for this repository and implements the FOP architecture. It is **not a clean-room
implementation**: the project worked with the upstream code, and sub-module names follow it so that checkpoints load.
Get the upstream authors' permission before making this repository public or licensing that file.

The project's own contribution is the A1 pairwise ranking loss and negative sampler, the tested training and evaluation
package, the dataset audit and the experiments.
