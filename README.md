# CSE 559: Acoustic Material Classification

Research prototype using COMSOL pressure responses, smartphone acoustic channel measurements, and SVM / CFRMLP classifiers.

## Research status (2026-12-05)

The synthetic production dataset is complete. Real-world feature extraction and shared-class domain adaptation experiments have been performed. Independent physical-specimen testing and glass recording collection remain outstanding.

| Experiment | SVM accuracy | CFRMLP accuracy |
|---|---:|---:|
| Four-class COMSOL, independent simulated geometries | 93.50% | 87.83% |
| Four recorded real-world object classes, orientation-held-out (exploratory) | 88.00% | 94.00% |
| Three shared classes, main nested real-only | 85.33% | 91.11% |
| Three shared classes, main nested transfer | 85.33% (weighted pooling) | 78.22% |
| Three shared classes, revised nested real-only | 84.00% | 87.11% |
| Three shared classes, revised nested transfer | 84.00% (weighted pooling) | 86.67% |

These are distinct tasks and protocols. Real-world four-class data include cloth, not glass. Results on held-out receiver orientations of the same objects do not establish generalization to unseen material specimens. Synthetic pretraining has not demonstrated an accuracy or sample-efficiency advantage over real-only training.

## Start here

- [Methodology and dataset contract](docs/METHODOLOGY.md)
- [Reproduction workflow](docs/REPRODUCE.md)
- [Results and limitations](docs/RESULTS.md)
- [Physical collection protocol](docs/DATA_COLLECTION.md)
- [Artifact inventory](docs/ARTIFACTS.md)
- [Original environment setup and demo instructions](docs/legacy-readme.md)

## Environment

Python 3.12 and uv. Use the existing platform-specific PyTorch configuration and lockfile:

```bash
uv sync --locked
uv run --no-sync python check_environment.py
```

The original `src/` package remains a software demonstration and baseline. Its artificial demo accuracy is not a research result. The experimental scripts retain their original standalone layouts and should be run from their own directories. See the reproduction guide for input archive names and commands.

## Data and artifacts

Keep original WAV recordings, COMSOL MPH files, generated NPZ arrays, trained checkpoints and bulky run outputs in controlled external storage, not in Git. Preserve original experiment ZIPs for reproducibility. The repository's existing ignore rules remain in force. Share only authorized data; do not publish recordings or private storage paths.

## Next steps

Collect glass at the five receiver orientations, confirm the fridge surface material, gather independent physical specimens and sessions, freeze candidate models before independent evaluation, and repeat shared-label transfer for four classes. PML and denser frequency sweeps are optional, on hold.
