"""How close is a rebuild to its original? Only reports; nothing feeds back into the rebuild."""
import sys, json, numpy as np, librosa, scipy.signal as ss
a, _ = librosa.load(sys.argv[1], sr=22050, mono=False); b, _ = librosa.load(sys.argv[2], sr=22050, mono=False); a, b = np.atleast_2d(a), np.atleast_2d(b); n = min(a.shape[1], b.shape[1]); a, b = a[:, :n], b[:, :n]
pw = lambda y, **k: sum(np.abs(librosa.stft(c, **k)) ** 2 for c in y)
A, B = pw(a, n_fft=4096, hop_length=1024), pw(b, n_fft=4096, hop_length=1024)
ch = lambda P: librosa.feature.chroma_stft(S=P, sr=22050, n_fft=4096); on = lambda y: librosa.onset.onset_strength(y=y, sr=22050)
ma, mb = librosa.feature.melspectrogram(S=A, sr=22050, n_mels=64), librosa.feature.melspectrogram(S=B, sr=22050, n_mels=64); la, lb = librosa.power_to_db(ma, ref=ma.max(), top_db=60), librosa.power_to_db(mb, ref=mb.max(), top_db=60)
f = np.arange(2049) * 22050 / 4096; m = (f > 200) & (f < 2500); hp = lambda P: librosa.feature.chroma_stft(S=P * m[:, None], sr=22050, n_fft=4096)
ca, cb = hp(A), hp(B); loud = A.sum(0) > np.percentile(A.sum(0), 10); cs = (ca * cb).sum(0) / (np.linalg.norm(ca, axis=0) * np.linalg.norm(cb, axis=0) + 1e-9)
sh = np.roll(cb, cb.shape[1] // 3, 1); cr = (ca * sh).sum(0) / (np.linalg.norm(ca, axis=0) * np.linalg.norm(sh, axis=0) + 1e-9)
oa, ob = on(a[0]), on(b[0]); r = lambda x, y: float(np.corrcoef(x, y)[0, 1]); k = min(len(oa), len(ob))
rms = lambda P: 10 * np.log10(P.sum(0) + 1e-6)
print(json.dumps(dict(loudness_curve=round(r(rms(A)[loud], rms(B)[loud]), 3), hits_in_time=round(r(oa[:k], ob[:k]), 3), hits_shifted_reference=round(r(oa[:k], np.roll(ob[:k], 37)), 3), pitch_content=round(float(cs[loud].mean()), 3), pitch_shifted_reference=round(float(cr[loud].mean()), 3), spectrum_picture=round(r(la.ravel(), lb.ravel()), 3), mean_band_error_db=round(float(np.abs(la - lb).mean()), 1))))
