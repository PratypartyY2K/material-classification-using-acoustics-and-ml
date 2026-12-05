# Reproduce the experiments

Run from the repository root after `uv sync --locked`. The synthetic ZIP is included in the repository; no COMSOL installation is required. Set `DATA` to an absolute directory containing the separately supplied real-world ZIP and `OUT` to an absolute output directory. The commands below use Bash; PowerShell users can substitute absolute paths directly.

```bash
export DATA=/absolute/path/to/research-data
export SYNTHETIC="$PWD/data/synthetic/production1000_dataset.zip"
export OUT="$PWD/results"
mkdir -p "$OUT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

## 1. Synthetic classification

```bash
uv run --no-sync python experiments/m5_final/run.py \
  --data "$SYNTHETIC" --out "$OUT/m5"
```

The input archive contains material/rigid long-format exports, wide spectra, frequency grid, geometry and chunk manifests, and validation markers. The script audits their consistency and produces 77-dimensional features:

`log10(max(abs(P_material - P_rigid), 1e-12))`

Geometry IDs 1–200 are development (800 spectra); 201–250 are reserved test (200). Learning curves use grouped development folds with 200/400/600/640 training spectra. The final SVM is selected by grouped development macro-F1; the final MLP uses seeds 42, 559 and 560. Outputs include audit.json, features.npz, learning_curve.csv, predictions.csv, metrics.json and checkpoints.

## 2. Physical CFR and reflection diagnostic

```bash
uv run --no-sync python experiments/m7_cir/run.py \
  --data "$DATA/Real_world_dataset.zip" --alignment gcc \
  --out "$OUT/results_gcc"
uv run --no-sync python experiments/m7_cir/summarize.py "$OUT/results_gcc"
```

The archive contains the original transmitted_playback_14s.wav and material/receiver-orientation directories. Older recordings and macOS metadata are excluded.

Broadband-weighted GCC estimates relative timing; robust linear correction accounts for timing drift. Welch cross-spectra estimate H(f)=Sxy(f)/Sxx(f) with a regularization floor. The script extracts the 77-frequency log-magnitude CFR and complex responses, coherence and impulse responses. The fixed echo gate is centered at the ideal excess delay of 1.936 ms, with half-width 0.65 ms. The alignment anchor is not a verified direct arrival. Use --alignment raw in a separate output directory to reproduce the original synchronization control.

## 3. Domain adaptation

Package the newly generated CIR outputs using the expected member paths:

```bash
uv run --no-sync python -m zipfile -c "$OUT/cir.zip" "$OUT/results_gcc"
uv run --no-sync python experiments/m7_domain_adaptation/run.py \
  --synthetic "$SYNTHETIC" --cir "$OUT/cir.zip" \
  --out "$OUT/transfer"
uv run --no-sync python experiments/m7_domain_adaptation/controls.py \
  --synthetic "$SYNTHETIC" --cir "$OUT/cir.zip" \
  --out "$OUT/transfer"
uv run --no-sync python experiments/m7_domain_adaptation/source_audit_export.py \
  --out "$OUT/transfer"
uv run --no-sync python experiments/m7_domain_adaptation/summarize.py \
  --cir "$OUT/cir.zip" --out "$OUT/transfer"
```

Alternatively, use the original m7_cir_experiment.zip as the CIR input. It must contain results_gcc/features.npz and results_gcc/diagnostics.csv.

Shared classes are wood, steel proxy and plastic; glass and cloth are excluded. Source training uses 600 spectra from 200 geometries. The target has 75 material recordings and 25 empty references. Five outer folds hold out an entire receiver orientation; four inner grouped folds select configurations. Scalers and covariance transforms use training data only. Reference-dependent variants assume same-orientation empty calibration is available at inference.

The experiments compare raw and compensated spectra, spectral shape/derivatives, CORAL, zero-shot inference, layer freezing, full fine-tuning, weighted SVM pooling, training budgets and distance-restricted pretraining. The original CFRMLP has 128 and 64 hidden units, ReLU and 0.2 dropout; the output size matches the class set.

## Interpretation and limitations

- COMSOL target distances span 0.5059–0.8980 m versus 0.40 m physically. Simulated plate-angle values were declared in radians; do not interpret the numerical range as degrees without resolving the convention. Physical receiver rotation is not material incidence-angle variation.
- Simulated pressure and smartphone CFR use different units, transducers and references. Empty-room subtraction is not equivalent to rigid-reference subtraction.
- Physical held-out orientations are development evidence, not independent specimen tests. Candidate exported models are fitted on all target development records.
- The 90.67% distance-restricted transfer result is exploratory; the matched nested comparisons do not demonstrate positive transfer. Do not select models using the reserved synthetic test set.
- The original archives contain full predictions and search tables. Only compact summaries are tracked here. Earlier M5 and M7 pilot scripts remain in the original experiment archives. Software versions and seeds can affect numerical reproduction.

Load serialized checkpoints only from trusted sources. Keep outputs under results/ (ignored by Git).
