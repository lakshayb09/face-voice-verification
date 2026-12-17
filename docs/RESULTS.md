# Results

Values are mean local English selection EER in percent, as printed in the [final presentation](../presentation/) (slides 14 and 15). Lower is better; 50 is chance.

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

## Per split

3-seed means (%) across all four splits:

| Model | Split 1 | Split 2 | Split 3 | Split 4 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original FOP baseline | 30.13 | 32.58 | 27.39 | 29.15 | 29.81 |
| A1: pairwise ranking loss | 22.48 | 25.51 | 22.00 | 21.26 | 22.81 |

### Per-run A1 selection EER (%)

| Run | A1 selection EER (%) | Baseline EER (%) | Difference |
| --- | ---: | ---: | ---: |
| Split 1, seed 1 | 20.84 | 28.35 | -7.51 |
| Split 1, seed 2 | 24.01 | 30.81 | -6.80 |
| Split 1, seed 3 | 22.58 | 31.23 | -8.65 |
| Split 2, seed 1 | 28.26 | 35.41 | -7.15 |
| Split 2, seed 2 | 24.03 | 31.70 | -7.67 |
| Split 2, seed 3 | 24.23 | 30.62 | -6.39 |
| Split 3, seed 1 | 24.15 | 27.54 | -3.39 |
| Split 3, seed 2 | 20.17 | 26.62 | -6.45 |
| Split 3, seed 3 | 21.66 | 28.01 | -6.35 |
| Split 4, seed 1 | 21.00 | 27.76 | -6.76 |
| Split 4, seed 2 | 20.58 | 29.07 | -8.49 |
| Split 4, seed 3 | 22.21 | 30.61 | -8.40 |
| **Mean** | **22.81** | **29.81** | **-7.00** |

## Reading the results

- A2 was trained at learning rate 1e-5. buffalo_l was compared with its own VGGFace control.

## Published work

| Work | Data | Reported EER (%) |
| --- | --- | ---: |
| Abdrakhmanova et al., IEEE Access 2024 | VoxCeleb1, audio vs visual | 24.1 |
| Tang et al., FAME 2024 | MAV-Celeb V2-EH / V1-EU | 20.07 / 21.76 |
