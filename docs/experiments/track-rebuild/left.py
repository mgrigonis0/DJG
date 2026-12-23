"""real clips: python left.py original.wav background.wav from to"""
import sys, json, numpy as np, soundfile as sf, scipy.signal as ss, librosa
SR = 44100; a, b = [float(v) for v in sys.argv[3:5]]; X, Z = [sf.read(p, dtype='float32', start=int(a * SR), stop=int(b * SR))[0] for p in sys.argv[1:3]]; dB = lambda v: 10 * np.log10(v + 1e-12); o = dict(all=round(float(dB((Z ** 2).mean()) - dB((X ** 2).mean())), 1))
for lo, hi in ((20, 120), (120, 500), (500, 2000), (2000, 8000), (8000, 18000)):
    s = ss.butter(4, [lo, hi], 'band', fs=SR, output='sos'); o[f'{lo}-{hi}'] = round(float(dB((ss.sosfilt(s, Z, axis=0) ** 2).mean()) - dB((ss.sosfilt(s, X, axis=0) ** 2).mean())), 1)
M = lambda x: np.log1p(100 * librosa.feature.melspectrogram(y=x.mean(1), sr=SR, n_fft=2048, hop_length=441, n_mels=64)); on = lambda m: np.maximum(0, np.diff(m, axis=1)).mean(0); oo, oz = on(M(X)), on(M(Z)); pk = ss.find_peaks(oo, height=np.percentile(oo, 80), distance=5)[0]
o['attack_strength_left'] = round(float(np.mean([oz[max(0, i - 1):i + 2].max() for i in pk]) / oo[pk].mean()), 2); print(json.dumps(o, default=float))
