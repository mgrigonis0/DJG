import sys, glob, os, json, pickle, numpy as np, subprocess
D = pickle.load(open(sys.argv[1], 'rb')); src = sys.argv[2]; files = sys.argv[3]
def decode(path, sr=11025):
    raw = subprocess.run(['ffmpeg', '-v', 'quiet', '-i', path, '-f', 'f32le', '-ac', '1', '-ar', str(sr), '-'], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)
import librosa
res = {}
for k, d in D.items():
    path = files[k] if isinstance(files, dict) else None
for k, d in D.items():
    path = eval(files)(k, d)
    y = decode(path); sr = 11025; hop = 256
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop)) ** 2; f = librosa.fft_frequencies(sr=sr, n_fft=1024)
    lo = np.log(S[f < 150].sum(0) + 1e-6); full = np.log(S.sum(0) + 1e-6); ft = np.arange(S.shape[1]) * hop / sr
    bars = np.array(d['bars']); beat = d['barlen'] / 4
    ph = d['phase']; s, e = d['body']
    # effective-grid margin: strong evidence on own grid lines vs the whole grid moved by 1,2,3 bars
    ev = d['ev']; st = d['strong']
    sc = [sum(ev[i] for i in st if (i - ph[i] - m) % 4 == 0) for m in range(4)]
    alt = max(sc[1:]); marg = (sc[0] - alt) / sc[0] if sc[0] > 0 else -1
    # downbeat check: energy jump (next beat minus previous beat, low band and full) at bar line + j beats
    def jump(t0, sig):
        a = (ft >= t0 - beat) & (ft < t0); b = (ft >= t0) & (ft < t0 + beat)
        return sig[b].mean() - sig[a].mean() if a.any() and b.any() else 0
    J = np.zeros(4)
    for i in st:
        for j in range(4): J[j] += max(0, jump(bars[i] + j * beat, lo)) + max(0, jump(bars[i] + j * beat, full))
    # beat regularity: bar lengths
    res[k] = dict(margin_eff=marg, J=J / max(J.max(), 1e-9))
    print(f"{k[:8]:8s} {d['name'][:36]:36s} eff-margin {marg:5.0%}  jump by beat-in-bar {np.round(J / max(J.max(),1e-9), 2)}", flush=True)
pickle.dump(res, open(sys.argv[1] + '.2', 'wb'))
