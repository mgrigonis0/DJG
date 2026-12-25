"""The sound of a track as a grid of numbers: 120 bands, one per semitone, 10 captures a second.

The representation holds two of these under `spectrum`: `track`, everything that sounds, and `background`, what is left after all found notes
and drum hits are taken out. Reading needs only Python:

    python spectrum.py representation.json background 30 45                  the level of 4 bands, 30 to 45 s
    s = read(rep, 'background', 30., 45.)     -> [(second, 120 powers)]
    levels(s, (0, 250, 2000, 6000, 30000))    -> [(second, dB per band)]     any split can be made afterwards; the split points here are only an example

A capture is the mean power (left and right averaged) over its own tenth of a second, 0 dB = a mean square of 1. Capture k covers k * step to (k + 1) * step seconds.
Band i is the semitone round MIDI pitch lowest_pitch + i, at A4 = 440 Hz. Powers add up: the sum of the bands is the power of the whole."""
import base64
import json
import math
import sys
import zlib

LOWEST, BANDS, STEP, ZERO, GRAIN = 16, 120, .1, -120., .5                     # E0 (20.6 Hz) to D#10 (19.9 kHz); a stored 1 is -119.5 dB, 0 is silence
WINDOWS = ((1000, 4096), (30000, 2048))                                       # up to this frequency, samples at 44100 Hz. About one capture long: kicks stay in their own
                                                                             # capture, but below about 200 Hz a tone spreads over neighbouring semitones (its exact pitch is in the notes)
hz = lambda pitch: 440 * 2 ** ((pitch - 69) / 12)


def capture(y, rate=44100, windows=WINDOWS, step=STEP):
    """y: channels x samples -> captures x 120 bytes"""
    import numpy as np
    edges = hz(np.arange(BANDS + 1) + LOWEST - .5); n_out = int(np.ceil(y.shape[1] / rate / step - 1e-9)); out = np.zeros((n_out, BANDS)); low = 0
    for top, n in windows:
        hop = n // 4; w = np.hanning(n + 1)[:-1]; x = np.pad(y, ((0, 0), (n // 2, n + hop))); T = (y.shape[1] + hop - 1) // hop + 1; f = np.arange(n // 2 + 2) * rate / n - rate / n / 2      # edges of the bins
        part = np.clip((np.minimum(edges[1:, None], f[None, 1:]) - np.maximum(edges[:-1, None], f[None, :-1])) / (rate / n), 0, 1)      # a bin on the border of two bands is shared
        use = (edges[:-1] >= low - 1e-6) & (edges[:-1] < top); part = part[use]; P = np.zeros((T, use.sum()))
        for c in x:
            for a in range(0, T, 512):
                i = np.arange(a, min(T, a + 512)); F = np.lib.stride_tricks.sliding_window_view(c, n)[i * hop]; P[i] += (abs(np.fft.rfft(F * w)) ** 2) @ part.T * 2 / n / (w ** 2).sum()
        low = top; P /= len(y)
        C = np.concatenate([np.zeros((1, P.shape[1])), np.cumsum(P, 0)]); at = np.arange(T + 1) * hop - hop / 2; t = np.arange(n_out + 1) * step * rate      # each frame stands for the hop round its middle
        D = np.stack([np.interp(t, at, v) for v in C.T], 1); out[:, use] = np.diff(D, axis=0) * hop / (step * rate)
    return np.clip(np.round((10 * np.log10(np.maximum(out, 1e-30)) - ZERO) / GRAIN), 0, 255).astype(np.uint8)


def pack(track, background):
    text = lambda a: base64.b64encode(zlib.compress(a.tobytes(), 9)).decode()
    return dict(lowest_pitch=LOWEST, bands=BANDS, step=STEP, db_zero=ZERO, db_grain=GRAIN, coding='bytes, capture by capture, low to high; 0 = silence, else db_zero + db_grain * byte; zlib, base64',
                track=text(track), background=text(background))


def read(rep, which, start=0., end=math.inf):
    s = rep['spectrum']; raw = zlib.decompress(base64.b64decode(s[which])); n = s['bands']; power = [0.] + [10 ** ((s['db_zero'] + s['db_grain'] * v) / 10) for v in range(1, 256)]
    first = max(0, int(start / s['step'] + 1e-6)); last = min(len(raw) // n, math.ceil(min(end, 1e9) / s['step'] - 1e-6))
    return [(k * s['step'], [power[v] for v in raw[k * n:(k + 1) * n]]) for k in range(first, last)]


def levels(rows, edges=(0, 250, 2000, 6000, 30000), lowest=LOWEST):
    """dB between the split points. A band that lies on a split point is shared"""
    def share(i, a, b):
        lo, hi = lowest + i - .5, lowest + i + .5; p = lambda f: 69 + 12 * math.log2(max(f, 1e-9) / 440); return max(0., min(hi, p(b)) - max(lo, p(a)))
    W = [[share(i, a, b) for i in range(len(rows[0][1]))] for a, b in zip(edges, edges[1:])] if rows else []
    return [(t, [10 * math.log10(max(sum(w * v for w, v in zip(ws, row)), 1e-12)) for ws in W]) for t, row in rows]


if __name__ == '__main__':
    with open(sys.argv[1]) as f:
        rep = json.load(f)
    for t, v in levels(read(rep, sys.argv[2], *map(float, sys.argv[3:5]))):
        print(f'{t:7.1f} s ', '  '.join(f'{x:6.1f}' for x in v))
