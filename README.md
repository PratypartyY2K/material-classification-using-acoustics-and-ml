# CSE 559: Acoustic Material Classification Using Channel Frequency Response

A research prototype for identifying materials from frequency-dependent acoustic reflections, using smartphone recordings, COMSOL simulations, and machine learning.

> **Project status:** The Python/PyTorch training infrastructure has been verified on Apple Silicon; Windows GPU execution has not yet been tested. The current 100% SVM and MLP accuracies are on **synthetic demonstration data only** and are **not evidence of successful real-world material classification**. The real WAV-to-CFR pipeline and physics-based validation are still in development.

## Research objective

Estimate the acoustic **Channel Frequency Response (CFR)** for different material specimens using a known transmitted chirp and a receiver microphone. Investigate whether repeatable material-induced differences in CFR can support supervised classification.

For a linear, approximately time-invariant measurement system:

\[
Y(f) = H(f)X(f) + N(f)
\]

- `X(f)`: known transmitted chirp spectrum
- `Y(f)`: recorded signal spectrum
- `H(f)`: total acoustic channel response, including direct sound, room reflections, material effects, and hardware response
- `N(f)`: additive noise

The **Channel Impulse Response (CIR)** is the inverse Fourier transform of the CFR. We plan to use CIR for reflection timing and, when resolvable, echo gating. For stable phase-aligned measurements, complex baseline subtraction can estimate the *sample-induced change* in the channel; it should not be confused with an intrinsic material reflection coefficient.

## Experimental approach

- **Transmitter:** Smartphone A playing the same known chirp in each trial (initially 500 Hz–8 kHz; 10 s).
- **Receiver:** iPhone recording uncompressed WAV at 48 kHz.
- **Geometry:** Both phones on the same side of the specimen, positioned and oriented consistently.
- **Initial recordings:** No-material baseline, cardboard, and exploratory metal trials.
- **Planned target classes:** Wood, metal, glass, plastic, and cloth.
- **Simulation:** COMSOL Pressure Acoustics, using controlled geometry and suitable acoustic material/boundary models.

Recordings and simulation outputs are not committed to the main Git repository by default.

## Cross-platform development using uv

**One codebase, one `pyproject.toml`, one committed `uv.lock`.** Python 3.12 is required.

- **Apple Silicon macOS:** normal PyPI `torch` wheel, using **MPS** when available.
- **Windows NVIDIA:** official **CUDA 13.0 (`cu130`)** PyTorch wheel, selected through a uv platform marker.
- **CPU:** training code falls back to CPU when a supported accelerator is not available. On Windows, a CUDA wheel may still install but runtime GPU support depends on drivers and hardware.

**Windows CUDA 13.0 is provisional until the teammate confirms their GPU model and driver with `nvidia-smi`.** Older cards/drivers may require a different backend and a regenerated lockfile. Do not install the CUDA toolkit just to run the prebuilt PyTorch wheels unless a separate workflow needs it.

### macOS (Apple Silicon)

```bash
uv python install 3.12
uv sync
uv run python check_environment.py
uv run python generate_demo.py
uv run python -m src.train --data data/processed/demo_cfr.npz --out results/demo --epochs 30
```

Expected: `MPS available: True` and `Training device: mps` on a supported Mac.

### Windows (PowerShell, NVIDIA)

First confirm driver and GPU:

```powershell
nvidia-smi
```

Install uv if needed (https://docs.astral.sh/uv/getting-started/installation/), then from the cloned repository:

```powershell
uv python install 3.12
uv sync
uv run python check_environment.py
uv run python generate_demo.py
uv run python -m src.train --data data/processed/demo_cfr.npz --out results/demo --epochs 30
```

Expected with a supported NVIDIA card/driver: `CUDA available: True` and `Training device: cuda`.

### Create and commit the shared lockfile

Run **once** after confirming the configuration:

```bash
uv lock
uv sync --locked
```

Commit `pyproject.toml`, `uv.lock`, `.python-version`, `README.md`, and updated source files. Each teammate then uses `uv sync --locked` (or `uv sync --frozen` only when deliberately foregoing validation).

> **Migration caution:** If the team's GitHub repository already has a `pyproject.toml`, merge the `[tool.uv.sources]` and `[[tool.uv.index]]` sections rather than blindly replacing its package definitions. The supplied file is a full starter configuration. Recreate `uv.lock` after the merge.

References: https://docs.astral.sh/uv/guides/integration/pytorch/ and https://pytorch.org/get-started/locally/.

### How GPU selection works

`src/train.py` and `check_environment.py` select **CUDA → MPS → CPU** at runtime. Dependency resolution and accelerator choice are separate: a CUDA PyTorch wheel is required on Windows before `torch.cuda.is_available()` can return true.

### Research reproducibility

The demo dataset is synthetic and its reported accuracy is **not evidence of material classification**. Real CFR training requires waveform alignment, channel estimation, group-based train/test splitting, and validated material measurements.

## Run the existing demonstration pipeline

Generate the artificial CFR-like dataset, if it does not already exist:

```bash
uv run python generate_demo.py
```

Train the baseline SVM and the PyTorch MLP:

```bash
uv run python -m src.train \
  --data data/processed/demo_cfr.npz \
  --out results/demo \
  --epochs 30
```

Observed smoke-test run:

```text
Data source: synthetic_demo
Training device: mps
Training records: 150 | Held-out records: 50
SVM accuracy: 1.000
MLP accuracy: 1.000
DEMO ONLY: synthetic results are not evidence of material classification.
Saved: results/demo
```

Outputs are saved under `results/demo/` (including model weights and metrics). **These results test the software only.** Do not cite them as research accuracy.

## Repository contents

```text
.
├── README.md
├── .gitignore
├── .python-version             # generated by uv when pinned
├── pyproject.toml              # generated by uv
├── uv.lock                     # generated by uv
├── check_environment.py
├── generate_demo.py
├── src/
│   ├── __init__.py
│   ├── features.py             # fixed-grid CFR feature dataset utilities
│   ├── models.py               # first PyTorch MLP
│   └── train.py                # SVM + MLP training/evaluation
├── data/
│   ├── raw/                    # local / external storage; not committed
│   └── processed/              # derived features; not committed by default
└── results/                    # training outputs; not committed
```

## Dataset contract for real experiments

The current training script expects an `.npz` containing:

| Key | Shape | Meaning |
|---|---|---|
| `X` | `(N, F)` | Float32 CFR-magnitude feature vectors in dB on a common frequency grid |
| `labels` | `(N,)` | Material class labels |
| `groups` | `(N,)` | Independent specimen/session identifiers; correlated repeats share one group |
| `frequencies_hz` | `(F,)` | Monotonically increasing frequency grid |
| `source` | Scalar string | `real`, `comsol`, or `synthetic_demo` |

The classifier currently expects validated CFR-derived features, **not raw WAV files**. Use `src.features.save_feature_dataset` to save compatible files after feature extraction.

### Evaluation principles

- Fit scalers on training data only.
- Keep correlated recordings together when splitting by specimen and session.
- Measure within-condition repeatability and between-material separation.
- Evaluate on held-out physical specimens or independent recording sessions where possible.
- Treat COMSOL-to-real transfer as a domain-shift problem; do not assume simulated pressure spectra are calibrated smartphone CFRs.

## Roadmap

- [x] Set up Python 3.12, uv, PyTorch, and Apple MPS on the Mac.
- [ ] Verify Windows GPU model, install compatible PyTorch build, and run the same smoke tests.
- [x] Run demonstration SVM and MLP pipelines.
- [ ] Implement receiver-to-transmitter chirp alignment and drift checks.
- [ ] Estimate complex CFR with regularized deconvolution.
- [ ] Compute CIR, phase-consistent baseline subtraction, and physically justified reflection gating.
- [ ] Quantify repeatability of measured CFR across baseline and specimen trials.
- [ ] Export comparable complex receiver responses from COMSOL.
- [ ] Produce a validated real-data CFR feature dataset.
- [ ] Evaluate SVM, MLP, and optionally 1D CNN on independent specimens/sessions.

## Version control

Keep `uv.lock` consistent for both platforms. Do **not** commit `.venv/`, raw WAV files, large COMSOL `.mph` files, or generated training checkpoints. Commit source code, `README.md`, `pyproject.toml`, `uv.lock`, and configuration files.

After replacing this README in the project root:

```bash
git add README.md
git commit -m "docs: update README for uv and CFR project"
git push origin main
```

The GitHub repository page updates only after the commit is pushed to the correct remote branch.
