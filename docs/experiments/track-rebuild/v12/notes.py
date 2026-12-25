"""Finding notes: our own listener hears the untouched mix, and its clear starts are the notes. How clear a start must be depends on two things
that can be checked in the sound: was the key silent just before, and do its overtones jump up there."""
import os
import numpy as np
import librosa
import scipy.ndimage as nd
from listener import HOP, RATE

FRESH, START, AGAIN, SURE, HELD = [float(v) for v in os.environ.get('NOTES', '.66,.76,.8,.9,.5').split(',')]
# how clear a start must be to be written: on a silent key whose overtones jump up; in general; on a key that already sounds and hardly rises.
# SURE: to be marked as sure. HELD: how clearly it must sound to be still held
FPS = RATE / HOP


def starts(O, least, gap=4):
    """peaks per key: frame (with a fraction), key 0..87, how clear"""
    i, k = np.nonzero((O == nd.maximum_filter1d(O, 2 * gap + 1, axis=0)) & (O > least)); a, b, c = O[np.maximum(i - 1, 0), k], O[i, k], O[np.minimum(i + 1, len(O) - 1), k]
    return i + np.clip(.5 * (a - c) / np.minimum(a - 2 * b + c, -1e-6), -.5, .5), k, b


def jumps(y, f, k):
    """by how many dB the three overtones that rise the most come up at each start. y: mono at RATE"""
    S = {w: 20 * np.log10(abs(librosa.stft(y, n_fft=w, hop_length=128)) + 1e-5) for w in (2048, 4096)}; out = np.zeros(len(f))
    for n, (a, q) in enumerate(zip(f / FPS, k + 21)):
        w = 4096 if q < 55 else 2048; D = S[w]; i, d = int(a * RATE / 128), int(w / 128 / 2.5); r = []
        if i - d - 4 < 0 or i + d + 6 >= D.shape[1]: continue
        for h in range(1, 9):
            b = int(440 * 2 ** ((q - 69) / 12) * h * w / RATE)
            if b > w / 2 - 3: break
            z = D[b - (h > 1):b + 3]; r.append(z[:, i + d:i + d + 5].mean(1).max() - z[:, i - d - 4:i - d + 1].mean(1).max())
        out[n] = np.sort(r)[-3:].mean()
    return out


def wanted(y, N, f, k, s):
    """which starts are written down"""
    i = np.round(f).astype(int); before = np.array([N[max(0, a - 9):max(1, a - 3), q].mean() for a, q in zip(i, k)]); up = jumps(y, f, k)
    return s > np.where((before < .2) & (up >= 8), FRESH, np.where((before > .5) & (up < 8), np.where(k + 21 < 48, .78, AGAIN), START))


def held(N, f, k):
    """frames until the key stops sounding for two frames, or is struck again"""
    i = np.round(f).astype(int); out = np.zeros(len(f))
    for j in range(len(f)):
        again = i[(k == k[j]) & (i > i[j] + 2)]; z = min(len(N), again.min() if len(again) else len(N)); off = N[i[j] + 3:z, k[j]] < HELD
        if len(off) > 1: off = off & np.r_[off[1:], True]
        out[j] = i[j] + 3 + (np.argmax(off) if off.any() else len(off)) - f[j]
    return out


def heard(net, y):
    """[start, end, key, how sure of the key, how sure of the name]"""
    y = librosa.resample(y.mean(0), orig_sr=44100, target_sr=RATE); N, O = net(y); f, k, s = starts(O, FRESH); g = wanted(y, N, f, k, s); f, k, s = f[g], k[g], s[g]; n = held(N, f, k); o = np.argsort(f)
    names = lambda i, q: float(max(O[max(0, i - 3):i + 4, q % 12::12].max(), 0))
    return [(float(f[j] / FPS), float((f[j] + n[j]) / FPS), int(k[j]) + 21, float(s[j]), names(int(round(f[j])), int(k[j]))) for j in o]
