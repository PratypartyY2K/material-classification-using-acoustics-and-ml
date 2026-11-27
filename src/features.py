"""Utilities for CFR data measured or simulated on a common frequency grid."""
import numpy as np


def complex_cfr_to_db(freq_hz, h_complex, target_hz, floor_db=-100.0):
    """Interpolate complex CFR, then return magnitude (dB) on a common grid.

    CFRs must share a meaningful source normalization and phase convention.
    Values outside the input frequency range are rejected, not extrapolated.
    """
    f = np.asarray(freq_hz, dtype=float)
    h = np.asarray(h_complex, dtype=np.complex128)
    target = np.asarray(target_hz, dtype=float)
    if f.ndim != 1 or h.shape != f.shape or len(f) < 2:
        raise ValueError('freq_hz and h_complex must be matching 1D arrays')
    if not np.all(np.diff(f) > 0):
        raise ValueError('Frequencies must be strictly increasing')
    if target.min() < f[0] or target.max() > f[-1]:
        raise ValueError('Target grid extends outside measured frequency range')
    h_int = np.interp(target, f, h.real) + 1j * np.interp(target, f, h.imag)
    mag_db = 20 * np.log10(np.maximum(np.abs(h_int), 10 ** (floor_db / 20)))
    return mag_db.astype(np.float32)


def save_feature_dataset(path, X, labels, groups, frequencies_hz, source='real'):
    """One row per independent measurement; groups identify sessions/specimens."""
    X = np.asarray(X, np.float32)
    labels = np.asarray(labels, dtype=str)
    groups = np.asarray(groups, dtype=str)
    frequencies_hz = np.asarray(frequencies_hz, np.float32)
    if X.ndim != 2 or len(labels) != len(X) or len(groups) != len(X):
        raise ValueError('X, labels, and groups have inconsistent shapes')
    if X.shape[1] != len(frequencies_hz):
        raise ValueError('Feature dimension != frequency grid length')
    if not np.isfinite(X).all():
        raise ValueError('Non-finite features encountered')
    np.savez_compressed(path, X=X, labels=labels, groups=groups,
                        frequencies_hz=frequencies_hz, source=source)
