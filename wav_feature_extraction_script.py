
# Read the WAV file and turn the sound into numbers.
# Keep differences in loudness between recordings.
def read_wav(path):
    fs, samples = wavfile.read(path)
    if fs != FS or samples.ndim != 1 or samples.dtype != np.int16:
        raise ValueError("Expected 48 kHz mono PCM16 WAV")
    return samples.astype(float) / 32768


#  Match the original sound with the recorded sound.
# Skip the silence and use the same eight seconds from both signals.
# 2 sec silence + 10 sec data + 2 sec silence 
# use middle 8 sec of 10 sec data
def align_signals(tx, rx):
    if len(tx) != 14 * FS:
        raise ValueError("Expected original 14-second transmitter WAV")
    tx = tx[2 * FS:12 * FS]
    template = tx[FS:2 * FS]
    x = tx[FS:9 * FS]
    y = rx - rx.mean()
    if len(y) < len(template):
        raise ValueError("Receiver recording is too short")
    corr = signal.correlate(y, template, mode="valid", method="fft")
    e = np.r_[0, np.cumsum(y * y)]
    score = np.abs(corr) / np.sqrt(
        np.maximum(e[len(template):] - e[:-len(template)], 1e-12)
        * np.dot(template, template)
    )
    peak = int(np.argmax(score))
    v = y[peak:peak + 8 * FS]
    if len(v) != len(x) or score[peak] <= 0:
        raise ValueError("Alignment failed")
    return x, v


# Find the different frequencies in the sound using Welch FFT.
# This helps us see how the material changes the sound at each frequency.
def extract_features(x, v):
    kw = dict(fs=FS, nperseg=4096, noverlap=2048)
    f, px = signal.welch(x, **kw)       # Power of the original sound
    _, py = signal.welch(v, **kw)       # Power of the recorded sound
    _, pxy = signal.csd(x, v, **kw)     # How the two sounds are related
# CFR tells us how the recorded sound differs from the original sound.
# It keeps information about both strength and phase.
    h = pxy / (px + px.max() * 1e-8)
    H = (np.interp(FREQUENCIES, f, h.real)
         + 1j * np.interp(FREQUENCIES, f, h.imag))
# PSD tells us how much sound power is present at each frequency.
# Express it in decibels and use the same 77 frequencies.
    P = np.interp(FREQUENCIES, f, 10 * np.log10(np.maximum(py, 1e-20)))
    return H, P  # Each contains 77 frequency values.


# Compare the material recordings with the no-object recordings.
# Subtract the average background response this helps reduce the effect of background sound and reflections.
# If there is no matching baseline leave those comparison values missing.
def subtract_baseline(H, P, labels, angles, sessions, geometry):
    D = np.full_like(H, np.nan)
    R = np.full_like(P, np.nan)
    valid = np.zeros(len(H), dtype=bool)
    for key in set(zip(sessions, geometry, angles)):
        m = (sessions == key[0]) & (geometry == key[1]) & (angles == key[2])
        b = m & (labels == "baseline")
        if b.any():
            D[m] = H[m] - H[b].mean(0)
            R[m] = P[m] - P[b].mean(0)
            valid[m] = True
    return D, R, valid




