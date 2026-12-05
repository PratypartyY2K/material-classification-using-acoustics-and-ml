# Results and interpretation

## Synthetic progression

| Stage | RBF SVM | CFRMLP |
|---|---:|---:|
| Original complex, 200-sample development | 24.50% | 25.50% |
| Rigid compensation magnitude | 56.00% | 54.00% |
| Optimized log-magnitude, development | 78.00% | 73.67% |
| Expanded independent synthetic evaluation | 93.50% | 87.83% |

Final independent SVM: 187/200, pooled macro-F1 0.9352. Final CFRMLP: 527/600 repeated predictions across three seeds on the same 200 spectra, pooled macro-F1 0.8763. Final recalls by material (wood/steel/glass/plastic): SVM 92/96/88/98%; CFRMLP 85.33/96/72.67/97.33%. These final tests use different geometries from the original development benchmark; not a paired accuracy improvement.

## Physical signal processing
Improved GCC reduced median residual timing error from 28.252 to 0.058 samples and increased median within-recording early/late CIR correlation from 0.0222 to 0.9722. These diagnostics are not absolute timing validation. No-object controls contain comparable energy inside the predicted echo gate. Three-class real-only full log-CFR: SVM 81.33%, CFRMLP 90.67%; gated CFR: 50.67%, 60.44%. Four recorded classes (wood, metal, plastic, cloth): full log-CFR SVM 88%, CFRMLP 94%, exploratory orientation-held-out. Prefer the full-channel response.

## Shared-class transfer
Initial source-only zero-shot models collapsed to 33.33% accuracy (chance). Initial full fine-tuning reached 81.33% vs 91.56% real-only under that pilot. Main nested CFRMLP comparison: 78.22% transfer vs 91.11% real-only. Revised matched schedule search: 86.67% vs 87.11%. Weighted SVM pooling did not improve its real-only counterpart (85.33% main, 84% extended). CORAL reduced the fixed-configuration transfer performance in the evaluated variant. Nearest-50 source geometry pretraining achieved an exploratory 90.67% compared with 92.44% raw real-only baseline. Source distance proximity is not true matching, and optimizer update counts differ.

The raw synthetic log-magnitude representation is near chance on source-development geometries (CFRMLP 33%, SVM 36.33%), whereas rigid-compensated log-magnitude is informative (92.33%, 96.17%). Strong real-only performance on the raw representation does not imply a useful transferable synthetic signal. The best observed transfer configuration remains exploratory.

**Conclusion:** simulation and physical object discrimination are feasible independently. Adaptation improves over failed zero-shot inference but does not establish a benefit of synthetic pretraining over real-only training. No independent physical-specimen accuracy has been established.

Detailed reports and executable experiment artifacts are indexed in the artifact guide. Reported metrics originate from the archived development experiments; reproducing them on a different software version or accelerator may produce small numerical differences.
