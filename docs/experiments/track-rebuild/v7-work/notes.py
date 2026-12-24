"""Finding notes: our own listener hears the untouched mix, and its clear starts are the notes. Nothing is taken out first and nothing is judged
afterwards: on 18 real songs with known notes both made the result worse."""
import os
import numpy as np
import librosa
import scipy.ndimage as nd
from listener import HOP, RATE

START, SURE, HELD = [float(v) for v in os.environ.get('NOTES', '.65,.8,.5').split(',')]      # how clear a start must be to be written; to be marked as sure; how clearly it must sound to be still held
FPS = RATE / HOP


def starts(O, least, gap=4):
    """peaks per key: frame (with a fraction), key 0..87, how clear"""
    i, k = np.nonzero((O == nd.maximum_filter1d(O, 2 * gap + 1, axis=0)) & (O > least)); a, b, c = O[np.maximum(i - 1, 0), k], O[i, k], O[np.minimum(i + 1, len(O) - 1), k]
    return i + np.clip(.5 * (a - c) / np.minimum(a - 2 * b + c, -1e-6), -.5, .5), k, b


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
    N, O = net(librosa.resample(y.mean(0), orig_sr=44100, target_sr=RATE)); f, k, s = starts(O, START); n = held(N, f, k); o = np.argsort(f)
    names = lambda i, q: float(max(O[max(0, i - 3):i + 4, q % 12::12].max(), 0))
    return [(float(f[j] / FPS), float((f[j] + n[j]) / FPS), int(k[j]) + 21, float(s[j]), names(int(round(f[j])), int(k[j]))) for j in o]
