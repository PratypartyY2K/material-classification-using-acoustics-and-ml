"""Create SYNTHETIC CFR-like data solely to test the training pipeline."""
from pathlib import Path
import numpy as np
from src.features import save_feature_dataset

rng = np.random.default_rng(2026)
f = np.linspace(500, 8000, 256)
classes = ['wood', 'metal', 'glass', 'plastic', 'cloth']
X, labels, groups = [], [], []
for idx, name in enumerate(classes):
    for session in range(8):
        # Session effect encourages us to test grouping rather than row splitting.
        session_shape = rng.normal(0, 0.5, size=f.size)
        for trial in range(5):
            curve = (-36 + idx * 1.5
                     + 5 * np.sin(f / (430 + 130 * idx) + 0.6 * idx)
                     + 1.8 * np.cos(f / (170 + idx * 35))
                     + session_shape + rng.normal(0, 0.4, size=f.size))
            X.append(curve)
            labels.append(name)
            groups.append(f'{name}_session_{session}')
path = Path('data/processed/demo_cfr.npz')
path.parent.mkdir(parents=True, exist_ok=True)
save_feature_dataset(path, X, labels, groups, f, source='synthetic_demo')
print('Wrote:', path, '| rows:', len(X), '| features:', len(f))
print('SYNTHETIC DEMO DATA. NOT EXPERIMENTAL MEASUREMENTS.')
