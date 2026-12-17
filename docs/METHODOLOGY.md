# Methodology

## Data flow

`data.py` loads the features, `splits.py` holds out speakers and builds verification pairs, `train.py` trains and keeps the
best epoch, and `eer.py` measures it. `verify_checkpoint.py` repeats the measurement from a saved checkpoint.

## Protocol

- 70 identities: 56 for training and 14 for validation, with no speaker on both sides.
- 4 speaker splits x 3 model seeds = 12 runs for the main comparisons. Some ideas were screened on seed 1 only (4 runs).
- **Standard** pairs allow any impostor. **Gender-constrained** pairs use impostors of the same gender, which is harder.
- **Selection EER** is the mean of the two EERs. The epoch with the lowest value is kept.
- Validation speakers overlap between splits, so the splits are not independent folds.

## A1 settings

Adam, learning rate 1e-4, weight decay 0.01, batch 128, dropout 0.5, OPL weight 2.0, pairwise weight 1.0, margin 0.2,
patience 100 epochs, at most 800 epochs.

The baseline uses learning rate 1e-5, so a comparison of A1 with the baseline reflects **two** changes: the added loss and the
higher learning rate.
