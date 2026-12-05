# Reproduction guide

Use Python 3.12 and the repository lockfile (`uv sync --locked`). Run the original experiment scripts in their own folders to avoid conflicting names such as run.py and models.py. CPU is sufficient. Keep original archive inputs in controlled local storage; use absolute paths. All commands below assume those original archives are available. See [artifact inventory](ARTIFACTS.md). The full archived packages include original detailed predictions, arrays and checkpoints; they are not intended to be committed to Git.

## 1. Synthetic production
COMSOL 6.4 with acoustic/structural licenses is required only to rerun simulations. Use production1000_cli.zip and production1000_setup.zip for the historical cluster-specific Java/SLURM workflow; the base MPH models remain on the cluster. The original scripts contain absolute HPC paths, so inspect and adapt to your environment before submission. Do not rerun completed jobs: the merged production1000_dataset.zip is the required input for ML. Preserve the validation markers and test split. COMSOL license errors must be distinguished from the existing-file safety guard; archive failed generated files before retrying, never overwrite validated chunks.

## 2. Expanded synthetic ML
```bash
mkdir -p local-runs/m5
unzip m5_expanded_final_experiment.zip -d local-runs/m5
cd local-runs/m5
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py --data /absolute/path/production1000_dataset.zip --out reproduced_results
```
Activate the repository environment or use its Python executable. The original archive README documents the learning curve, metrics and checkpoints.

## 3. Real-world extraction and CIR
From the repository root, extract the original experiment archives into separate local directories:
```bash
mkdir -p local-runs/m7-cir local-runs/m7-real
unzip m7_cir_experiment.zip -d local-runs/m7-cir
unzip m7_real_world_features.zip -d local-runs/m7-real
cd local-runs/m7-cir
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py --data /absolute/path/Real_world_dataset.zip --alignment gcc --out reproduced_gcc
python summarize.py reproduced_gcc
```
The raw alignment variant is a historical control; use --alignment raw and a separate output directory. The initial 12 kHz pipeline is in m7-real (extract.py, evaluate_overlap.py); it is not the final synchronization method.

## 4. Three-class domain adaptation
```bash
mkdir -p local-runs/m7-domain
unzip m7_domain_adaptation_complete.zip -d local-runs/m7-domain
cd local-runs/m7-domain
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py --synthetic /absolute/path/production1000_dataset.zip --cir /absolute/path/m7_cir_experiment.zip --out reproduced_results
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python controls.py --synthetic /absolute/path/production1000_dataset.zip --cir /absolute/path/m7_cir_experiment.zip --out reproduced_results
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python source_audit_export.py --out reproduced_results
python summarize.py --cir /absolute/path/m7_cir_experiment.zip --out reproduced_results
```
The CIR archive must include results_gcc/features.npz and results_gcc/diagnostics.csv. To use freshly extracted data, create a ZIP with those exact member paths (copy reproduced_gcc outputs into results_gcc in a temporary directory first). Do not overwrite original results. The three-class pilot uses m7_three_class_transfer.zip, with m5_expanded_final_experiment.zip and m7_real_world_features.zip as its inputs.

## 5. Reporting
Use the independent synthetic test metrics and grouped real-world development metrics as separate evidence. No model has been independently validated on new physical specimens. Keep the full predictions, search tables and diagnostics with the original experiment archives. Reproduction with different PyTorch/scikit-learn versions may not be bitwise identical. Load joblib or PyTorch checkpoints only from trusted sources.
