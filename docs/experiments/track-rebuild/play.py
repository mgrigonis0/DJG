"""Rebuilds a track from its representation file. Reads the JSON named on the command line and nothing else: no audio, no samples.

    python play.py representation.json out.wav [--parts dir]

Every sound is generic synthesis: drums are a gliding sine, filtered noise and a few ringing tones; notes are sums of sine
partials. All levels, times and spectra come from the file."""
import sys, json, wave, os
import numpy as np

SR = 44100
db = lambda x: 10 ** (np.asarray(x, float) / 20)


def fall(n, t10, t30, hold=0.):
    """envelope that has dropped 10 dB after t10 ms and 30 dB after t30 ms, then goes on at that rate"""
    t = np.arange(n) / SR * 1000 - hold
    t10 = max(t10, 1.); t30 = max(t30, t10 + 2.)
    d = np.where(t < t10, -10 * t / t10, -10 - 20 * (t - t10) / (t30 - t10))
    return db(np.minimum(d, 0)) * (d > -70)


def band_noise(rng, n, lo, hi):
    m = max(n, 16384)
    f = np.fft.rfftfreq(m, 1 / SR)
    X = np.fft.rfft(rng.standard_normal(m)) * ((f >= lo) & (f < hi))
    x = np.fft.irfft(X, m)
    return x[:n] / (x.std() + 1e-12)


def drum(s, edges, seed):
    n = int(SR * min(3., max([80] + [b[2] * 2 for b in s['noise'] if b[0] > -80] + [r[2] * 2 for r in s['rings']] + ([s['body']['t30_ms'] * 2] if s.get('body') else [])) / 1000))
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    if 1:
        for (lv, t10, t30), lo, hi in zip(s['noise'], edges[:-1], edges[1:]):
            if lv > -80:
                x += db(lv) * band_noise(rng, n, lo, hi) * fall(n, t10, t30)
        for hz, lv, t30 in s['rings']:
            x += db(lv) * np.sqrt(2) * np.sin(2 * np.pi * hz * np.arange(n) / SR + rng.uniform(0, 6.28)) * fall(n, t30 / 3, t30)
    b = s.get('body')
    if b:
        t = np.arange(n) / SR * 1000
        f = b['end_hz'] + (b['start_hz'] - b['end_hz']) * np.exp(-t / max(b['glide_ms'], .5))
        x += db(b['db']) * np.sqrt(2) * np.sin(2 * np.pi * np.cumsum(f) / SR) * fall(n, b['t10_ms'], b['t30_ms'])
    y = x
    k = int(.001 * SR); y[:k] *= np.linspace(0, 1, k)
    k = int(.004 * SR); y[-k:] *= np.linspace(1, 0, k)
    return y


def note(s, hz, dur, attack, seed):
    """unit-level (peak of the envelope = 0 dB RMS) note"""
    rng = np.random.default_rng(seed)
    rel = max(s['release_ms'], 8) / 1000
    n = int((dur + rel * 2) * SR); t = np.arange(n) / SR
    a = db(s['recipe_db']) * (np.array(s['recipe_db']) > -59); a /= np.sqrt((a ** 2).sum()) + 1e-12
    x = np.zeros(n)
    for h, g in enumerate(a, 1):
        if g > 0 and hz * h < 20000: x += g * np.sqrt(2) * np.sin(2 * np.pi * hz * h * t + rng.uniform(0, 6.28))
    att = max(attack or 5, 2) / 1000                                     # not measured: a plain quick start
    e = np.minimum(1, t / att) * db(-s['fall_db_s'] * np.minimum(np.maximum(0, t - att), dur))
    e = e * np.where(t > dur, db(-20 * (t - dur) / rel), 1)
    k = int(.003 * SR); e[-k:] *= np.linspace(1, 0, k)
    return x * e


def add(y, x, t):
    i = int(round(t * SR)); a = max(0, -i); e = min(len(x), len(y) - i)
    if e > a: y[i + a:i + e] += x[a:e]


def build(R):
    """the parts and their plain sum: every level is the hit's or note's own, nothing is balanced afterwards"""
    N = int(R['duration'] * SR); parts = {}
    for i, s in enumerate(R['drums']['sounds']):
        x = drum(s, R['drums']['band_edges_hz'], 100 + i); y = parts[s['id']] = np.zeros(N)
        for t, sid, v in R['drums']['hits']:
            if sid == s['id']: add(y, x * db(v), t)
    for i, s in enumerate(R['sounds']):
        y = parts[s['id']] = np.zeros(N); cache = {}
        for q in R['notes']:
            if q['sound'] == s['id']:
                k = (q['pitch'], round(q['held'], 2), q['attack_ms'] and round(q['attack_ms']))
                if k not in cache: cache[k] = note(s, q['hz'], q['held'], q['attack_ms'], 1000 + i * 131 + q['pitch'])
                add(y, cache[k] * db(q['db']), q['time'])
    return sum(parts.values()) if parts else np.zeros(N), parts


def save(path, y, peak=None):
    if peak:
        y = y * min(1, peak / (np.abs(y).max() + 1e-12))
    with wave.open(path, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(y, -1, 1) * 32767).astype('<i2').tobytes())


if __name__ == '__main__':
    R = json.load(open(sys.argv[1]))
    y, parts = build(R)
    save(sys.argv[2], y, .98)
    if '--parts' in sys.argv:
        d = sys.argv[sys.argv.index('--parts') + 1]; os.makedirs(d, exist_ok=True)
        for k, x in parts.items():
            save(f'{d}/{k}.wav', x)
