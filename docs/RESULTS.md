# Results

Values are mean local English selection EER in percent, as printed in the [final presentation](../presentation/) (slides 14 and 15). Lower is better; 50 is chance.
They are local validation results, not an independent test or an official score.

| Version | EER (%) | Runs | Status |
| --- | ---: | ---: | --- |
| **A1: pairwise ranking loss** | **22.81** | 12 | **Final, retained** |
| W3: InfoNCE loss | 29.60 | 12 | Rejected |
| Original FOP baseline | 29.81 | 12 | Reference |
| W2: XLS-R voice features | 31.08 | 12 | Rejected |
| W1: ArcFace loss | 32.67 | 12 | Rejected |
| A2: cross-modal attention | 33.28 | 4 | Rejected |
| G7.1: direct pair classifier | 33.94 | 4 | Rejected |
| SCV-lite | 34.53 | 4 | Rejected |
| buffalo_l face encoder | 35.87 | 4 | Rejected |

**Note on A1:** 22.81% is the value approved in the presentation; the run logs in `versions/02_a1_pairwise_FINAL/results/` do not reproduce it.

## Per split

3-seed means (%), as labelled on the chart on slide 15. The same note applies to this table: the run logs do not reproduce these
labels. The chart's own "Mean" labels also differ from the headline values above.

| Model | Split 1 | Split 2 | Split 3 | Split 4 | Mean (chart label) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original FOP baseline | 25.13 | 28.23 | 22.39 | 24.15 | 25.33 |
| A1: pairwise ranking loss | 22.81 | 25.67 | 21.2 | 22.92 | 24.90 |

The presentation gives no individual seed values.

## Reading the results

- Do not rank 4-run and 12-run means together without saying so: the 4-run versions were screened on seed 1 only.
- A2 was trained at learning rate 1e-5. buffalo_l was compared with its own VGGFace control.
- A3, ResNet293 and B.5 have no EER on the presentation's results slides. Their logs are in their version folders.

## Published work, for context only

| Work | Data | Reported EER (%) |
| --- | --- | ---: |
| Abdrakhmanova et al., IEEE Access 2024 | VoxCeleb1, audio vs visual | 24.1 |
| Tang et al., FAME 2024 | MAV-Celeb V2-EH / V1-EU | 20.07 / 21.76 |

Datasets, identities and protocols differ, so this is not a head-to-head comparison.
