# Experimental methodology

## Research question
Can acoustic signals be used to classify materials with neural networks, including held-out simulated geometries and physical measurements? The simulation and real-world experiments have different sensing conditions and label sets.

## COMSOL
Four homogeneous materials: wood (1), steel (2), glass (3), plastic (4). 250 geometries with one spectrum per material per geometry and a matching ideal sound-hard rigid reference. Each response is complex receiver pressure at 77 frequencies: 500–800 Hz at 25 Hz intervals and 850–4000 Hz at 50 Hz intervals. Receiver point 4, frequency-domain pressure response. Development geometry IDs 1–200 (800 spectra); IDs 201–250 (200 spectra) reserved for final testing. The expanded dataset contains 77,000 material and 19,250 rigid frequency rows, excluding headers. No material properties enter the classifier.

Feature: log10(max(abs(P_material - P_rigid), 1e-12)), 77 real values. Train-only StandardScaler. The final RBF SVM uses C=100, gamma=scale, no PCA; its parameters were selected on development geometries. The original CFRMLP is 77–128–64–K with ReLU and 20% dropout, Adam lr=0.001, weight decay=0.0001, batch size 32, 60 epochs. Final CFRMLP evaluations use seeds 42, 559, 560. Learning curves use 200, 400, 600, 640 training spectra in five development folds; their fixed SVM includes PCA95 and their MLP uses seed 42. The final fit uses all 800 development spectra.

## Physical recordings
Two smartphones, 15 cm nominal separation, both 40 cm from the surface, fixed material and transmitter, receiver orientation 0/15/30/45/60 degrees. 48 kHz, 16-bit mono WAV. Known 14-second playback: two seconds silence, ten seconds active chirp + WGN, two seconds silence. 25 recordings each of wood door, fridge metal, plastic window, cloth, and no object; glass absent. Exclude Old (ignore) and system metadata.

The full-channel transfer function is estimated by cross-spectral H1 estimation, H(f)=Sxy(f)/(Sxx(f)+epsilon), where Sxy uses conjugate(X)*Y. The improved 48 kHz pipeline uses partial-PHAT broadband GCC timing, a robust Theil–Sen linear fit and interpolated drift correction; Welch Hann windows of 8192 samples, 50% overlap, floor 1e-6 times peak source PSD. Extract the same 77 frequencies. Full-channel log10(max(abs(H),1e-12)) is the primary real-world feature; retain complex CFR, coherence and CIR diagnostics. Timing correction does not establish absolute cross-recording phase. The measured channel includes speaker, microphone, direct path and room multipath.

Ideal specular geometry gives excess path (2*hypot(0.40,0.075)-0.15) m and relative delay ~1.936 ms at 343 m/s. A fixed 1.3 ms gate around this delay was evaluated but no-object controls show strong overlapping energy; gated features underperform full-channel CFR. The synchronization anchor is not a verified direct path.

## Domain adaptation
Shared label space: plastic, steel proxy, wood. Exclude synthetic glass and real cloth; preserve original archives. Source development: 600 spectra / 200 geometries; source holdout: 150 spectra / 50 geometries. Target: 75 recordings / 5 receiver orientations; 25 no-object references. Source and target have different pressure units, reference physics, nominal distances, orientation mechanisms and transducer responses. Source nominal distances 0.5059–0.8980 m; target 0.40 m. Source thetaPlate sweep is declared in radians, with numeric export -19.73 to 19.37; do not label it ±20 degrees.

Five outer leave-one-receiver-orientation-out folds, 60 train and 15 test; inner four grouped folds for selection (45 train/15 validation). All fitting uses only training data; reference variants assume an empty calibration at the inference orientation is available. Compare raw/compensated log magnitudes, complex subtraction, reference ratio, mean-centered spectral shape and derivatives accounting for actual frequency spacing. CORAL-style target-to-source alignment uses regularized covariance; compare zero-label transfer, head/partial/full fine-tuning, schedule tuning, weighted SVM pooling, geometry-restricted pretraining and low-data curves. Repeated seed predictions do not increase independent sample count.

## Evidence boundaries
Independent simulated geometries are not independent physical environments. The repeated real-world recordings are of the same material-associated objects; orientation-held-out evaluation cannot prove material rather than object/room recognition. Fridge metal is only a provisional steel proxy. Missing glass and new specimens prevent a final four-class physical transfer test. Never choose a model on reserved test accuracy or characterize exploratory best results as independent validation.
