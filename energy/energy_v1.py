"""
SHP-Harmo - energy level (1-10) and energy curve.

Our own algorithm. Depends only on numpy, scipy (BSD) and librosa (ISC).
No Essentia code or models are used here.

Idea in plain words: a track feels "energetic" when it is
  1. busy with drums and hits        (percussive density + onset strength)
  2. bright / has lots of top end    (hi-hats, claps, noise, open filters)
  3. full and dense across the range (many frequency bands active at once)
  4. has kick and bass driving it    (low-end punch)
  5. loud and squashed               (loudness, low crest factor)
  6. fast                            (tempo, small weight)
Each ingredient is measured every half second, turned into a 0..1 score
against fixed reference ranges, mixed with weights, smoothed over ~8 s,
and mapped to the 1..10 scale. The track's number is taken from its
main body (upper half of the curve), so long intros don't drag it down.

Usage:
  python energy.py meta.json audio_dir out.json
"""
import sys, os, json
import numpy as np
import scipy.signal as sps
import librosa

SR = 22050
HOP = 512
NFFT = 2048
STEP_S = 0.5          # curve resolution
SMOOTH_S = 8.0        # smoothing window for the curve

# Reference ranges: value that counts as "very low" (0) and "very high" (1).
# Fixed, so a track's score doesn't depend on what else is in the library.
ANCHORS = {
    'perc':   (0.15, 0.55),   # share of energy that is percussive
    'onset':  (1.0, 5.0),     # mean onset strength (log-spectral flux)
    'bright': (-22.0, -8.0),  # dB of energy above 2.5 kHz vs total
    'full':   (0.30, 0.90),   # share of bands within 35 dB of the loudest
    'low':    (-16.0, -2.0),  # dB of 35-150 Hz energy vs total
    'loud':   (-22.0, -8.0),  # short-term K-weighted loudness, dB(LUFS-ish)
    'crest':  (16.0, 7.0),    # peak-to-RMS in dB (reversed: lower = more energy)
}
WEIGHTS = {
    'perc': 0.17, 'onset': 0.20, 'bright': 0.20, 'full': 0.13,
    'low': 0.15, 'loud': 0.10, 'crest': 0.05,
}
TEMPO_RANGE = (95.0, 145.0)
TEMPO_WEIGHT = 0.10   # share of the final track score given to tempo


def _biquad_highshelf(fs, f0=1500.0, gain_db=4.0, q=0.71):
    A = 10 ** (gain_db / 40); w0 = 2 * np.pi * f0 / fs
    a = np.sin(w0) / (2 * q); c = np.cos(w0)
    b = [A * ((A + 1) + (A - 1) * c + 2 * np.sqrt(A) * a), -2 * A * ((A - 1) + (A + 1) * c),
         A * ((A + 1) + (A - 1) * c - 2 * np.sqrt(A) * a)]
    aa = [(A + 1) - (A - 1) * c + 2 * np.sqrt(A) * a, 2 * ((A - 1) - (A + 1) * c),
          (A + 1) - (A - 1) * c - 2 * np.sqrt(A) * a]
    return np.array(b) / aa[0], np.array(aa) / aa[0]


def k_weight(y, fs):
    """Approximate ITU-R BS.1770 K-weighting: high-pass ~40 Hz + high shelf."""
    b, a = sps.butter(2, 40.0 / (fs / 2), 'highpass')
    y = sps.lfilter(b, a, y)
    b, a = _biquad_highshelf(fs)
    return sps.lfilter(b, a, y)


def scale(x, lo, hi):
    return np.clip((np.asarray(x) - lo) / (hi - lo), 0.0, 1.0)


def raw_features(y):
    """Per-frame raw ingredients, then averaged into STEP_S windows."""
    S = np.abs(librosa.stft(y, n_fft=NFFT, hop_length=HOP)) ** 2
    H, P = librosa.decompose.hpss(S, margin=1.0)
    freqs = librosa.fft_frequencies(sr=SR, n_fft=NFFT)
    tot = S.sum(0) + 1e-10
    perc = P.sum(0) / (H.sum(0) + P.sum(0) + 1e-10)
    bright = 10 * np.log10(S[freqs >= 2500].sum(0) / tot + 1e-10)
    low = 10 * np.log10(S[(freqs >= 35) & (freqs < 150)].sum(0) / tot + 1e-10)
    mel = librosa.power_to_db(librosa.feature.melspectrogram(S=S, sr=SR, n_mels=48, fmax=10000))
    full = (mel > mel.max(0, keepdims=True) - 35).mean(0)
    onset = librosa.onset.onset_strength(S=librosa.power_to_db(
        librosa.feature.melspectrogram(S=P, sr=SR, n_mels=64)), sr=SR)
    yk = k_weight(y, SR)
    ms = librosa.feature.rms(y=yk, frame_length=NFFT, hop_length=HOP)[0] ** 2
    peak = librosa.util.frame(np.pad(np.abs(y), (NFFT // 2, NFFT // 2)), frame_length=NFFT,
                              hop_length=HOP).max(0)
    n = min(len(perc), len(ms), len(peak), len(onset))
    per_step = int(round(STEP_S * SR / HOP))
    nsteps = n // per_step
    def pool(x, fn=np.mean):
        x = np.asarray(x[:nsteps * per_step]).reshape(nsteps, per_step)
        return fn(x, axis=1)
    # loudness & crest over 3 s windows (short-term loudness style)
    ms_s = pool(ms); pk_s = pool(peak, np.max)
    k = int(3.0 / STEP_S)  # 6 steps
    ms3 = np.convolve(ms_s, np.ones(k) / k, mode='same')
    pk3 = sps.order_filter(pk_s, np.ones(k + 1 - k % 2), k - k % 2)
    feats = {
        'perc': pool(perc), 'onset': pool(onset), 'bright': pool(bright),
        'full': pool(full), 'low': pool(low),
        'loud': -0.691 + 10 * np.log10(ms3 + 1e-10),
        'crest': 20 * np.log10(pk3 + 1e-9) - 10 * np.log10(ms3 + 1e-10),
    }
    return feats


def energy_curve(feats):
    """0..1 energy per step, smoothed."""
    e = sum(WEIGHTS[k] * scale(feats[k], *ANCHORS[k]) for k in WEIGHTS) / sum(WEIGHTS.values())
    k = int(SMOOTH_S / STEP_S)
    win = np.hanning(k); win /= win.sum()
    return np.convolve(np.pad(e, k // 2, mode='edge'), win, mode='same')[k // 2: k // 2 + len(e)]


def to_level(x):
    """0..1 -> 1..10 (one decimal)."""
    return np.round(1 + 9 * np.clip(x, 0, 1), 1)


def analyse(path, bpm=None):
    y, _ = librosa.load(path, sr=SR, mono=True)
    feats = raw_features(y)
    curve = energy_curve(feats)
    loud_enough = feats['loud'] > np.percentile(feats['loud'], 10) - 1  # skip silent tails
    body = np.sort(curve[loud_enough])[len(curve[loud_enough]) // 2:]  # upper half = main body
    if bpm is None:
        bpm = float(np.atleast_1d(librosa.beat.beat_track(y=y, sr=SR)[0])[0])
    t = scale(bpm, *TEMPO_RANGE)
    track01 = (1 - TEMPO_WEIGHT) * body.mean() + TEMPO_WEIGHT * t
    parts = {k: float(np.mean(scale(feats[k], *ANCHORS[k]))) for k in WEIGHTS}
    raw = {k: float(np.median(v)) for k, v in feats.items()}
    return {
        'energy': float(to_level(track01)),
        'energy_peak': float(to_level(np.percentile(curve, 95))),
        'energy_low': float(to_level(np.percentile(curve, 10))),
        'bpm': bpm,
        'ingredients_0to1': parts,
        'raw_medians': raw,
        'curve_step_s': STEP_S,
        'curve': [float(v) for v in to_level(curve)],
    }


if __name__ == '__main__':
    meta = json.load(open(sys.argv[1]))
    audio_dir, out_path = sys.argv[2], sys.argv[3]
    out = {}
    for fname, info in meta.items():
        r = analyse(os.path.join(audio_dir, fname), info.get('bpm'))
        out[fname] = dict(info, **r)
        print(f"{r['energy']:4.1f}  (low {r['energy_low']:.1f} / peak {r['energy_peak']:.1f})  "
              f"{info['artist']} - {info['title']}   "
              + ' '.join(f"{k}={v:.2f}" for k, v in r['raw_medians'].items()))
    json.dump(out, open(out_path, 'w'))
