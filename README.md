# CSE 559 CFR material classification: starter project

Target machine: Apple Silicon Mac, 16 GB RAM, Python 3.12. For latest PyTorch MPS acceleration, use macOS 15+; the scripts automatically use CPU if MPS is unavailable.

## 1. Setup (Terminal)

```bash
cd cse559-cfr-starter
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python check_environment.py
```

For macOS, install Python 3.12 (arm64) before running the commands. Check `uname -m` prints `arm64`. Avoid installing x86_64 Python under Rosetta.

## 2. Test the neural-network code (synthetic data)

```bash
python generate_demo.py
python -m src.train --data data/processed/demo_cfr.npz --out results/demo --epochs 30
```

Find metrics in `results/demo/metrics.json` and model in `results/demo/cfr_mlp.pt`.

**These synthetic curves exist ONLY to test code wiring. Their accuracy says nothing about real material discrimination.**

## 3. Real feature dataset specification

Create one `.npz` file containing:
- `X`: shape `(N, F)`, float32, CFR magnitude in dB on a shared frequency grid
- `labels`: shape `(N,)`, strings such as `wood`, `metal`, etc.
- `groups`: shape `(N,)`, strings identifying *independent measurement session/specimen*; every correlated repeat must share a group
- `frequencies_hz`: shape `(F,)`, monotonically increasing frequencies in Hz
- `source`: `real` or `comsol` (a scalar string)

Create real datasets with `src.features.save_feature_dataset`. Example:

```python
import numpy as np
from src.features import save_feature_dataset

# Replace with REAL, validated CFR values, not placeholder numbers.
# save_feature_dataset('data/processed/real_cfr.npz', X, labels, groups, frequencies_hz, source='real')
```

Train using:
```bash
python -m src.train --data data/processed/real_cfr.npz --out results/real
```

## 4. What is NOT implemented yet

- Time alignment and sampling-clock drift compensation between phones
- Reference-chirp deconvolution / reliable complex CFR estimation
- Baseline CIR subtraction, echo time-gating, and phase quality checks
- Import of COMSOL complex pressure CSV outputs, calibrated source normalization
- Evaluation on truly independent specimen/session/simulation-domain test sets

These stages require the **exact transmitted WAV**, all receiver WAVs, geometry metadata, and COMSOL export formats. Do not train on arbitrary FFT magnitudes and label them CFR.

## 5. Interpretation safeguards

The `GroupShuffleSplit` holds out entire session/specimen groups, preventing trivial leakage between repeated trials. If the dataset is too small to yield all classes in both splits, training exits with a clear error rather than report meaningless accuracy.

SVM is a benchmark; MLP is the first PyTorch classifier. Standardization is fit on the training split only. Both operate on the *same fixed-grid CFR features*. Do not mix simulated and real-world feature vectors without documenting normalization and domain-shift handling.
