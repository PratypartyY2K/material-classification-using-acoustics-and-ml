# M7.4 — Broadband channel impulse response and fixed reflection gate

Inputs: `Real_world_dataset.zip`, original 48 kHz mono WAVs. 125 current recordings (25 each cloth, metal, plastic, wood, and no object), excluding `Old (ignore)` and macOS files. Original transmitted waveform has 10 s active excitation between 2 s silence intervals.

Geometry: 0.15 m Tx–Rx separation, both 0.40 m from the surface, assumed sound speed 343 m/s. Ideal specular excess delay: `(2*hypot(.4,.075)-.15)/343 = 1.936 ms`. Receiver orientation is the grouping variable, not plate incidence angle. Actual microphone/speaker acoustic centers and direct arrival are not verified.

Two alignment methods are compared:
- `raw`: local normalized waveform cross-correlation.
- `gcc`: partial PHAT broadband-weighted cross-correlation, with exponent 0.9, soft band edges 400–600 Hz and 7500–8200 Hz. The initial coarse search is raw correlation in both methods.

Both use 20 half-second local timing estimates, robust Theil–Sen linear fit, and interpolated sample-clock correction. The fit can be affected by path switching; the slope is not proof of actual clock error. The relative time zero is a correlation alignment anchor, not a verified direct path. H1 cross-spectral transfer estimation uses Hann Welch windows of 8192 samples with 50% overlap, regularization floor 1e-6 times max source PSD. IFFT with soft band taper yields estimated CIR. Fixed Tukey echo gate is 1.936 ms ±0.65 ms; anchor gate is ±0.55 ms. The short time window smooths the recovered spectrum: the 77 grid values are not independent high-resolution frequency measurements. Early and late CIRs are independently estimated after the shared timing correction; their correlation measures within-recording repeatability, not cross-object or cross-session generalization.

Features: full log-CFR, gated log-CFR, and gated-to-anchor log magnitude ratio, on the original 77-frequency grid (500–4000 Hz). All 125 recordings are retained, including timing outliers. Classifier evaluation excludes no-object records; the shared three-class experiment additionally excludes cloth. All material records from one receiver orientation are held out together. StandardScaler fits on training only; SVM C=1 gamma=scale, CFRMLP 77–128–64–K, ReLU, dropout .2, Adam .001, weight decay .0001, batch 32, 60 epochs, seeds 42/559/560. No hyperparameter tuning or source-domain transfer performed here.

Results: broadband alignment greatly improves median lag residual and early/late CIR agreement, but the no-object control has strong repeatable energy within the same fixed window. Gated features underperform full-channel log-CFR. Do not claim isolation of material-only reflections. The nominal direct path assumption and negative control do not establish a physically calibrated reference. This is an exploratory experiment on existing recordings of the same physical objects, not independent material-specimen evaluation.

## Reproduce

Dependencies: numpy, scipy, pandas, soundfile, scikit-learn, torch, matplotlib.

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py --data /path/to/Real_world_dataset.zip --alignment raw --out results
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py --data /path/to/Real_world_dataset.zip --alignment gcc --out results_gcc
python summarize.py results
python summarize.py results_gcc
```

`results` = initial raw synchronization; `results_gcc` = broadband synchronization. Each includes diagnostics, full CIR arrays, 77-dimensional features, scores/predictions, summaries, and plots. `H_full`, `H_gated` are complex arrays. The two-phase methods use distinct alignment score scales; compare lag residual, coherence and early/late correlation rather than block alignment scores across methods.
