# Architecture

Code: `flag2027/model.py` (network, OPL, score) and `flag2027/pairwise.py` (A1 loss).

| Part | Layers | Used for |
| --- | --- | --- |
| Face branch | Linear 4096 -> 128, BatchNorm, ReLU, Dropout 0.5, L2 normalisation | Training and verification |
| Voice branch | Linear 192 -> 128, then the same layers, with separate weights | Training and verification |
| Gate | Concatenate (256), Linear -> 128, BatchNorm, ReLU, Linear 128 -> 128, sigmoid | Training only |
| Fusion | `g * tanh(z_face) + (1 - g) * tanh(z_voice)`, elementwise | Training only |
| Classifier | Linear 128 -> 56 training identities | Training only |

Linear layers start with Xavier-uniform weights and biases of 0.01. Gated fusion is part of the original FOP design.

## Verification

`d = || tanh(z_face) - tanh(z_voice) ||`. Below a chosen threshold is a match. The classifier is not used, so the model
applies to people it has never seen. In code, `match_scores` returns `-d` (higher = match), while `predict_pairs.py`
writes `d` (lower = match).

## Training objective

`L = L_CE + 2.0 * L_OPL + 1.0 * L_pair`

- **L_CE**: identity cross-entropy on the fused vector.
- **L_OPL** (from FOP): `(1 - mean cosine of same-identity pairs) + 0.7 * mean |cosine of different-identity pairs|`.
- **L_pair** (added in A1), margin m = 0.2:
  `1/2 * mean[ max(0, m + d(f_i,v_i) - d(f_i,v_j)) + max(0, m + d(f_i,v_i) - d(f_k,v_i)) ]`

`v_j` and `f_k` are an impostor voice and face from the same batch. They always belong to another identity, and about half
are drawn from the same gender.
