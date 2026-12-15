# CSE 559: Acoustic Material Classification Using CFR

A research prototype for classifying materials using COMSOL acoustic simulations, smartphone recordings, and machine learning (SVM and CFRMLP).

## Research objective

Can reflected acoustic signals distinguish materials, and can simulated acoustic data improve classification of physical recordings?

We estimate the channel frequency response (CFR) of a known transmitted signal. The measured response includes direct sound, reflections, room multipath and the speaker/microphone response. It is not an intrinsic material reflection coefficient.

## Experimental setup

**Simulation:** 250 geometries, four materials (wood, steel, glass, plastic), and a geometry-matched rigid reference for each geometry. The frequency grid contains 77 points: 500–800 Hz at 25 Hz spacing and 850–4000 Hz at 50 Hz spacing.

**Physical measurements:** Two smartphones, 15 cm apart and nominally 40 cm from the target. The transmitter and material remain fixed; the receiver rotates through 0°, 15°, 30°, 45° and 60°. Recordings are mono, 48 kHz, 16-bit WAV, using the original 14-second chirp + white Gaussian noise playback (10 seconds active).

The current physical dataset contains 25 recordings each of wood, fridge metal, plastic, cloth and no object. Glass is not yet recorded. The fridge surface is provisionally treated as steel for transfer learning.

## Results

| Evaluation | SVM | CFRMLP |
|---|---:|---:|
| COMSOL, four classes, held-out geometries | 93.50% | 87.83% |
| Physical recordings, four classes, held-out receiver orientation | 88.00% | 94.00% |
| Three shared classes, nested real-only evaluation | 85.33% | 91.11% |
| Three shared classes, nested domain adaptation | 85.33% | 78.22% |
| Revised matched search, real-only | 84.00% | 87.11% |
| Revised matched search, domain adaptation | 84.00% | 86.67% |

CFRMLP results average three seeds. The physical four-class task includes cloth instead of glass. Physical results are exploratory: repeats of the same objects at unseen receiver orientations do not establish generalization to new specimens.

Rigid-reference log-magnitude compensation substantially improves synthetic classification. Broadband synchronization improves physical CFR repeatability, but the no-object control also contains energy in the expected echo window. Full-channel CFR outperforms gated features. In the HPC reproduction, synthetic and four-class physical accuracies matched the original results. The revised three-class fine-tuning protocol achieved 90.22% versus 88.44% real-only (original: 86.67% versus 87.11%). The main protocol remained negative-transfer in both runs; weighted SVM pooling did not improve accuracy. Positive transfer is therefore environment-sensitive, not robustly established. See [HPC reproduction](reports/hpc/README.md) for the paired results and environment.

## Environment

Python 3.12 and uv. The committed lockfile retains the team's existing platform-specific PyTorch configuration (Linux CUDA 12.4, Windows CUDA 13.0, macOS MPS/CPU). GPU support depends on the hardware and driver; CPU is sufficient for the research scripts.

```bash
uv python install 3.12
uv sync --locked
uv run --no-sync python check_environment.py
```

Optional software smoke test:

```bash
uv run --no-sync python generate_demo.py
uv run --no-sync python -m src.train --data data/processed/demo_cfr.npz --out results/demo --epochs 30
```

The demo uses artificial data and its accuracy is not a research result.

## Repository layout

```text
src/                              # original feature/model/training utilities
experiments/
  m5_final/                       # synthetic validation and classification
  m7_cir/                         # WAV-to-CFR, synchronization and CIR
  m7_domain_adaptation/           # feature alignment, nested training and controls
data/synthetic/                   # exported COMSOL dataset
data/real/                        # original physical WAV dataset (Git LFS)
wav_feature_extraction_script.py  # WAV alignment, CFR/PSD and baseline subtraction
reports/                          # compact benchmark summaries
docs/REPRODUCE.md                 # inputs, methods and execution commands
```

See [Reproduce the experiments](docs/REPRODUCE.md) for the complete workflow. COMSOL is not needed to run the ML experiments.

## Data

The [COMSOL dataset](data/synthetic/production1000_dataset.zip) is included in Git: 77,000 material pressure records and 19,250 rigid-reference records, plus geometry and frequency metadata. The [real-world dataset](data/real/Real_world_dataset.zip) is included via Git LFS and contains the physical recordings and original transmitted playback. After cloning, run `git lfs pull` to retrieve the actual archive. For an offline submission, ensure the ZIP is present rather than its LFS pointer. Generated features, models, large results and COMSOL model files remain outside Git.

For the documented physical and domain-adaptation commands, set `DATA` to the absolute path of `data/real` in the repository. The root-level `wav_feature_extraction_script.py` documents the WAV reading, normalized cross-correlation alignment, CFR/PSD extraction and baseline subtraction functions; the executable final GCC/CIR workflow is in `experiments/m7_cir/run.py`.

## Remaining work

Collect glass recordings and independent specimens/sessions, confirm material labels, and evaluate frozen models on new physical data. Repeat shared-label transfer with glass included. PML and additional frequency sweeps remain on hold.
