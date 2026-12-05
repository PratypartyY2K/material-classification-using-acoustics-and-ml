# CSE 559 M5.6–M5.7 expanded synthetic evaluation
Run from this directory:

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py --data /path/to/production1000_dataset.zip --out reproduced_results

Dependencies: Python, numpy, pandas, scikit-learn, torch, joblib. Tested with scikit-learn 1.8.0 and torch 2.10.0+cpu.

Features: log10(max(abs(Pmaterial-Prigid),1e-12)); 77 frequencies. Material IDs 1–4 map to wood, steel, glass, plastic. SVM serialized classes are zero-based indices into that order. Geometry IDs 1–200 development, 201–250 final test. Curve: five GroupKFold folds, nested training geometry subsets, fixed SVM scaler/PCA95/C100/gamma scale; CFRMLP seed 42 only. Final SVM selected by five-fold development macro-F1 across 64 configurations. Final CFRMLP uses original architecture and 60 epochs, seeds 42,559,560. No test-based model selection. All three CFRMLP checkpoints retained. Final test predictions across seeds are repeated predictions, not independent observations. Models require compatible reference-compensated features; direct smartphone inference has not been validated. Only load serialized models from trusted sources.
