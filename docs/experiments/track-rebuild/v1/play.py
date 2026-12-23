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


def late(y, ms):
    """one side a little later than the other (+ = right side late)"""
    d = int(round(abs(ms) * SR / 1000))
    if d:
        c = 1 if ms > 0 else 0; y = np.pad(y, ((0, 0), (0, d))); y[c] = np.roll(y[c], d)
    return y


def spread(a, b, pan, corr):
    """two unrelated unit signals -> left, right with this balance (dB, + = right) and this likeness (-1..1)"""
    m, s = np.sqrt((1 + corr) / 2), np.sqrt((1 - corr) / 2)
    l, r = m * a + s * b, m * a - s * b
    g = 10 ** (pan / 20); k = np.sqrt(2 / (1 + g * g))
    return np.stack([l * k, r * k * g])


def band_noise(rng, n, lo, hi):
    m = max(n, 16384)
    f = np.fft.rfftfreq(m, 1 / SR)
    X = np.fft.rfft(rng.standard_normal(m)) * ((f >= lo) & (f < hi))
    x = np.fft.irfft(X, m)
    return x[:n] / (x.std() + 1e-12)


def drum(s, edges, seed):
    n = int(SR * min(3., max([s['length_ms'] * 1.6 + 60] + [b[2] * 2 for b in s['noise']]) / 1000))
    rng = np.random.default_rng(seed)
    parts = []
    for v in range(2):
        x = np.zeros(n)
        for (lv, t10, t30), lo, hi in zip(s['noise'], edges[:-1], edges[1:]):
            if lv > -80:
                x += db(lv) * band_noise(rng, n, lo, hi) * fall(n, t10, t30)
        for hz, lv, t30 in s['rings']:
            x += db(lv) * np.sqrt(2) * np.sin(2 * np.pi * hz * np.arange(n) / SR + rng.uniform(0, 6.28)) * fall(n, t30 / 3, t30)
        parts.append(x)
    b = s.get('body')
    if b:
        t = np.arange(n) / SR * 1000
        f = b['end_hz'] + (b['start_hz'] - b['end_hz']) * np.exp(-t / max(b['glide_ms'], .5))
        x = db(b['db']) * np.sqrt(2) * np.sin(2 * np.pi * np.cumsum(f) / SR) * fall(n, b['t10_ms'], b['t30_ms'])
        body = np.stack([x, x])
    else:
        body = 0
    y = spread(parts[0], parts[1], s['pan_db'], s['corr']) + body
    k = int(.001 * SR); y[:, :k] *= np.linspace(0, 1, k)
    k = int(.004 * SR); y[:, -k:] *= np.linspace(1, 0, k)
    return late(y, s.get('right_late_ms', 0))


def note(s, hz, dur, seed):
    """unit-level (peak of the envelope = 0 dB RMS) stereo note"""
    rng = np.random.default_rng(seed)
    rel = max(s['release_ms'], 8) / 1000
    n = int((dur + rel * 2) * SR); t = np.arange(n) / SR
    rec = list(s['recipe_db'])
    a = db(rec) * (np.array(rec) > -59)
    a /= np.sqrt((a ** 2).sum()) + 1e-12
    out = []
    for v in range(2):
        x = np.zeros(n)
        for h, g in enumerate(a, 1):
            f = hz * h
            if g > 0 and f < 20000:
                c = s.get('shimmer_cents', 0) * (.5 if v else -.5)
                x += g * np.sqrt(2) * np.sin(2 * np.pi * f * 2 ** (c / 1200) * t + rng.uniform(0, 6.28))
        out.append(x)
    att = max(s['attack_ms'], 2) / 1000
    e = np.minimum(1, t / att)
    e = e * db(-s['fall_db_s'] * np.minimum(np.maximum(0, t - att), dur))
    e = e * np.where(t > dur, db(-20 * (t - dur) / rel), 1)
    k = int(.003 * SR); e[-k:] *= np.linspace(1, 0, k)
    return late(spread(out[0] * e, out[1] * e, s['pan_db'], s['corr']), s.get('right_late_ms', 0))


def add(y, x, t):
    i = int(round(t * SR)); a = max(0, -i); e = min(x.shape[1], y.shape[1] - i)
    if e > a:
        y[:, i + a:i + e] += x[:, a:e]


def bar_time(R, bar, beat):
    g = R['grid'][0]
    return g['time'] + ((bar - 1) * 4 + beat - 1) * 60 / g['bpm']


def band_power(y, edges):
    """mean power (both sides averaged) in each band"""
    n = 1 << 16; f = np.fft.rfftfreq(n, 1 / SR); P = np.zeros(len(f)); w = np.hanning(n); c = 0
    for i in range(0, y.shape[1] - n, n // 2):
        P += (np.abs(np.fft.rfft(y[:, i:i + n] * w)) ** 2).mean(0); c += 1
    P /= max(c, 1) * (w ** 2).sum() * n / 2
    return np.array([P[(f >= a) & (f < b)].sum() for a, b in zip(edges[:-1], edges[1:])])


def build(R, balance=True):
    """returns the finished mix and its parts (before the final balance)"""
    N = int(R['track']['duration_s'] * SR); E = R['mix']['band_edges_hz']; parts = {}
    for i, s in enumerate(R['drums']['sounds']):
        x = drum(s, E, 100 + i); y = np.zeros((2, N))
        for bar, beat, sid, v in R['drums']['hits']:
            if sid == s['id']:
                add(y, x * db(v), bar_time(R, bar, beat))
        parts[s['id']] = y
    ib = 60 / R['grid'][0]['bpm']
    for i, s in enumerate(R['sounds']):
        y = np.zeros((2, N)); cache = {}
        for q in R['notes']:
            if q['sound'] == s['id']:
                k = (q['pitch'], round(q['beats'], 2))
                if k not in cache:
                    hz = R['track']['tuning_hz'] * 2 ** ((q['pitch'] - 69) / 12)
                    cache[k] = note(s, hz, q['beats'] * ib, 1000 + i * 131 + q['pitch'])
                add(y, cache[k] * db(q['db']), bar_time(R, q['bar'], q['beat']))
        parts[s['id']] = y
    y = sum(parts.values()) if parts else np.zeros((2, N))
    if balance:                                              # overall tone, then loudness per bar, as measured in the file
        n = 1 << int(np.ceil(np.log2(N + SR))); f = np.fft.rfftfreq(n, 1 / SR)
        have = 10 * np.log10(band_power(y, E) + 1e-12); want = np.array(R['mix']['spectrum_db'])
        g = np.clip(want - have, -6, 6)
        c = np.sqrt(np.array(E[:-1]) * np.array(E[1:]))
        G = db(np.interp(np.log(np.maximum(f, 1)), np.log(c), g))
        y = np.fft.irfft(np.fft.rfft(y, n) * G, n)[:, :N]
        tt, gg = [], []
        for b in R['mix']['bars']:
            a, z = [int(max(0, bar_time(R, b['bar'] + k, 1)) * SR) for k in (0, 1)]
            p = 10 * np.log10((y[:, a:z] ** 2).mean() + 1e-12) if z > a and a < N else -120
            tt.append((a + z) / 2); gg.append(np.clip(b['db'] - p, -3, 3) if p > -60 else 0)
        y = y * db(np.interp(np.arange(N), tt, gg))
    return y, parts


def save(path, y, peak=None):
    if peak:
        y = y * min(1, peak / (np.abs(y).max() + 1e-12))
    with wave.open(path, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(y.T, -1, 1) * 32767).astype('<i2').tobytes())


if __name__ == '__main__':
    R = json.load(open(sys.argv[1]))
    y, parts = build(R)
    save(sys.argv[2], y, .98)
    if '--parts' in sys.argv:
        d = sys.argv[sys.argv.index('--parts') + 1]; os.makedirs(d, exist_ok=True)
        for k, x in parts.items():
            save(f'{d}/{k}.wav', x)
