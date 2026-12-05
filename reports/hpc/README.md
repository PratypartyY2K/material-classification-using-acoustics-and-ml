# HPC reproduction (2026-12-05)

All three research pipelines executed successfully on the repository checkout. The results below were supplied by the team from the HPC execution; the nested summary script reported that completeness and prediction-level accuracy checks passed.

## Environment

Python 3.12.13; Linux x86_64; PyTorch 2.6.0+cu124; NumPy 2.5.5; SciPy 1.18.1; scikit-learn 1.9.1. NVIDIA RTX A4500 / CUDA 12.4 available; research scripts train on CPU.

## Results

| Evaluation | SVM | CFRMLP |
|---|---:|---:|
| Synthetic four-class test | 93.50% | 87.83% |
| Physical four-class full CFR | 88.00% | 94.00% |
| Physical three-class full CFR | 81.33% | 90.22% |
| Main nested real-only | 85.33% | 85.78% |
| Main nested adaptation | 85.33% | 80.89% |
| Revised nested real-only | 84.00% | 88.44% |
| Revised nested adaptation | 84.00% | 90.22% |

Synthetic test: 187/200 SVM predictions correct and 527/600 CFRMLP predictions across three seeds on the same 200 spectra. Pooled macro-F1: 0.935225 and 0.876494 respectively. SVM development CV macro-F1: 0.910031 (C=100, gamma=scale, standard scaling, no PCA).

All 125 current physical WAV recordings processed. Full CFR outperformed gated CFR and echo ratio. The original benchmark summaries remain in the sibling report directories.

The revised adaptation protocol improved accuracy by 1.78 percentage points (four additional correct predictions across three seeds on the same 75 recordings); the original run showed a 0.44 point decrease. The main protocol remained negative in both environments. Differences in dependencies, features or inner-fold selection may contribute; the cause has not been isolated. The revised protocol independently selects configurations for each model family, so this comparison does not isolate the causal effect of pretraining. No independent physical-specimen test has been performed.

- [Nested results](all_nested_results.csv)
- [Selected revised neural network configurations](schedule_configurations.csv)
