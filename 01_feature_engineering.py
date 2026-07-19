"""
Feature engineering for the Multi-View Fusion Network (MVFN) on the
Epileptic Seizure Recognition (Bonn University / UCI) EEG dataset.

Builds three feature views from each 178-sample, 1-second EEG segment
(sampling rate fs = 173.61 Hz):
  1. Time-domain view      : the raw (standardized) 178-sample waveform
  2. Frequency-domain view : FFT/Welch-PSD derived band-power & spectral
                              shape features
  3. Time-frequency view   : Discrete Wavelet Transform (db4, 4-level)
                              sub-band energy & entropy features

Outputs (in /home/claude/eeg_project/data/):
  X_time.npy, X_freq.npy, X_wave.npy, y_binary.npy, y_multiclass.npy,
  freq_feature_names.json, wave_feature_names.json
"""
import numpy as np
import pandas as pd
import pywt
from scipy.signal import welch
from scipy.stats import entropy as shannon_entropy
import json
import time

FS = 173.61  # Hz, sampling rate reported for this dataset in the source literature

t0 = time.time()
df = pd.read_csv('/home/claude/eeg_project/data/dataset.csv')
X_raw = df.loc[:, 'X1':'X178'].values.astype(np.float64)   # (11500, 178)
y = df['y'].values.astype(int)                              # 1..5

print("Raw data shape:", X_raw.shape)

# ---------- Targets ----------
y_binary = (y == 1).astype(int)     # 1 = seizure (ictal), 0 = non-seizure
y_multiclass = y.copy()             # 1..5, five original classes
np.save('/home/claude/eeg_project/data/y_binary.npy', y_binary)
np.save('/home/claude/eeg_project/data/y_multiclass.npy', y_multiclass)

# ---------- View 1: time-domain (standardized raw signal) ----------
X_time = (X_raw - X_raw.mean(axis=1, keepdims=True)) / (X_raw.std(axis=1, keepdims=True) + 1e-8)
np.save('/home/claude/eeg_project/data/X_time.npy', X_time.astype(np.float32))
print("Time-domain view:", X_time.shape, " done in %.1fs" % (time.time() - t0))

# ---------- View 2: frequency-domain (Welch PSD band powers + spectral shape) ----------
BANDS = {
    'delta': (0.5, 4),
    'theta': (4, 8),
    'alpha': (8, 13),
    'beta':  (13, 30),
    'gamma': (30, 60),
}

def freq_features(sig):
    freqs, psd = welch(sig, fs=FS, nperseg=min(128, len(sig)))
    total_power = np.trapezoid(psd, freqs) + 1e-12
    feats = []
    for (lo, hi) in BANDS.values():
        mask = (freqs >= lo) & (freqs < hi)
        band_power = np.trapezoid(psd[mask], freqs[mask]) if mask.sum() > 1 else 0.0
        feats.append(band_power / total_power)     # relative band power
    feats.append(total_power)
    psd_norm = psd / (psd.sum() + 1e-12)
    feats.append(shannon_entropy(psd_norm + 1e-12))          # spectral entropy
    feats.append(freqs[np.argmax(psd)])                      # peak frequency
    cumsum = np.cumsum(psd)
    sef95_idx = np.searchsorted(cumsum, 0.95 * cumsum[-1])
    feats.append(freqs[min(sef95_idx, len(freqs) - 1)])      # spectral edge freq (95%)
    feats.append(np.sum(freqs * psd) / (np.sum(psd) + 1e-12))  # mean frequency
    return feats

freq_feature_names = [f'rel_power_{b}' for b in BANDS] + \
    ['total_power', 'spectral_entropy', 'peak_freq', 'sef95', 'mean_freq']

t1 = time.time()
X_freq = np.array([freq_features(row) for row in X_raw])
X_freq = (X_freq - X_freq.mean(axis=0)) / (X_freq.std(axis=0) + 1e-8)
np.save('/home/claude/eeg_project/data/X_freq.npy', X_freq.astype(np.float32))
with open('/home/claude/eeg_project/data/freq_feature_names.json', 'w') as f:
    json.dump(freq_feature_names, f)
print("Freq-domain view:", X_freq.shape, " done in %.1fs" % (time.time() - t1))

# ---------- View 3: time-frequency (DWT sub-band energy + entropy) ----------
WAVELET = 'db4'
LEVEL = 4

def wavelet_features(sig):
    coeffs = pywt.wavedec(sig, WAVELET, level=LEVEL)   # [cA4, cD4, cD3, cD2, cD1]
    feats = []
    names = []
    labels = ['cA4', 'cD4', 'cD3', 'cD2', 'cD1']
    total_energy = sum(np.sum(c ** 2) for c in coeffs) + 1e-12
    for lbl, c in zip(labels, coeffs):
        energy = np.sum(c ** 2)
        rel_energy = energy / total_energy
        p = (c ** 2) / (np.sum(c ** 2) + 1e-12)
        ent = shannon_entropy(p + 1e-12)
        feats.extend([rel_energy, ent, np.std(c)])
        names.extend([f'{lbl}_relenergy', f'{lbl}_entropy', f'{lbl}_std'])
    return feats, names

t2 = time.time()
wave_rows = [wavelet_features(row) for row in X_raw]
X_wave = np.array([r[0] for r in wave_rows])
wave_feature_names = wave_rows[0][1]
X_wave = (X_wave - X_wave.mean(axis=0)) / (X_wave.std(axis=0) + 1e-8)
np.save('/home/claude/eeg_project/data/X_wave.npy', X_wave.astype(np.float32))
with open('/home/claude/eeg_project/data/wave_feature_names.json', 'w') as f:
    json.dump(wave_feature_names, f)
print("Time-freq (wavelet) view:", X_wave.shape, " done in %.1fs" % (time.time() - t2))

print("\nTOTAL feature engineering time: %.1fs" % (time.time() - t0))
print("View dimensionalities -> time:", X_time.shape[1], "freq:", X_freq.shape[1], "wave:", X_wave.shape[1])
