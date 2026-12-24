"""Made-up tracks with known sounds AND a known background: python made.py outdir. 'c' is for developing, 'd' is kept aside.
Hits differ a little from each other, notes have vibrato and a filter that closes, there are quiet hidden chord notes, and a background that must stay."""
import sys, json, numpy as np, soundfile as sf, scipy.signal as ss
SR = 44100; db = lambda x: 10 ** (np.asarray(x, float) / 20)
def bn(rng, n, lo, hi):
    m = max(n, 16384); f = np.fft.rfftfreq(m, 1 / SR); x = np.fft.irfft(np.fft.rfft(rng.standard_normal(m)) * ((f > lo) & (f < hi)), m); return x[:n] / x.std()
def fall(n, t60): return 10 ** (-3 * np.arange(n) / SR / t60)
def kick(r, f1):
    n = int(.35 * SR); t = np.arange(n) / SR; f = f1 + r.uniform(150, 170) * np.exp(-t / .02); x = np.sin(2 * np.pi * np.cumsum(f) / SR) * fall(n, .3) * .6; return x + bn(r, n, 2000, 7000) * fall(n, .015) * .05
def snare(r, f1): 
    n = int(.3 * SR); t = np.arange(n) / SR; return .22 * np.sin(2 * np.pi * f1 * t) * fall(n, .12) + bn(r, n, 900, 9000) * fall(n, r.uniform(.17, .21)) * .13 + bn(r, n, 300, 900) * fall(n, .1) * .05
def hat(r, f1, L=.07):
    n = int(L * 2.5 * SR); return bn(r, n, f1, 15000) * fall(n, L) * .06 + np.sin(2 * np.pi * (f1 * 1.27) * np.arange(n) / SR) * fall(n, L) * .012
def tone(r, hz, dur, kind):
    n = int((dur + .25) * SR); t = np.arange(n) / SR; x = np.zeros(n)
    P = dict(bass=(12, 1.3, .006, .35, .04), pad=(24, 1.1, .06, 9, .2), lead=(16, 1., .004, .5, .08), pluck=(10, 1.6, .003, .18, .1))[kind]; H, slope, att, dec, rel = P
    vib = np.cumsum(hz * (1 + (.004 * np.sin(2 * np.pi * 5.3 * t + r.uniform(0, 6)) * np.minimum(1, t / .2) if kind == 'lead' else 0)) * np.ones(n)) / SR
    for h in range(1, H + 1):
        if hz * h < 16000: x += h ** -slope * (0.35 if kind == 'lead' and h % 2 == 0 else 1) * np.sin(2 * np.pi * h * vib + r.uniform(0, 6.28)) * np.exp(-t / dec * (1 + .12 * h * (kind != 'pad')))
    e = np.minimum(1, t / att) * np.where(t > dur, np.exp(-(t - dur) / rel * 3), 1); e[-400:] *= np.linspace(1, 0, 400); return x * e
def make(v, seed, bpm, bars, roots, chords, mel, f):
    r = np.random.default_rng(seed); ib = 60 / bpm; N = int((bars * 4 * ib + 2) * SR); S = {}; hits = []; notes = []; T0 = .5
    def put(name, x, t, pan=0.):
        y = S.setdefault(name, np.zeros((N, 2), np.float32)); i = int(round(t * SR)); m = min(len(x), N - i); g = np.sqrt([1 - pan, 1 + pan]); y[i:i + m] += (x[:m, None] * g)
    T = lambda b, k: T0 + (b * 4 + k - 1) * ib
    def N_(s, b, k, beats, p, lv, pan=0.):
        g = lv + r.uniform(-1.5, 1.5); t = T(b, k) + r.normal(0, .002); put(s, tone(r, 440 * 2 ** ((p - 69) / 12), beats * ib, s if s != 'quiet' else 'pad') * db(g), t, pan); notes.append(dict(sound=s, time=round(t, 4), held=round(beats * ib, 3), pitch=p))
    def H_(s, x, b, k, lv, pan=0.): t = T(b, k); g = lv + r.uniform(-1.5, 1.5); put(s, x * db(g), t, pan); hits.append([round(t, 4), s, round(g, 1)])
    for b in range(bars):
        gap = b % 16 in (14, 15); c = b % len(roots)
        if not gap:
            for k in (1, 2, 3, 4): H_('kick', kick(r, f[0]), b, k, 0)
            if b % 4 == 3: H_('kick', kick(r, f[0]), b, 4.75, -3)
        if b >= 2:
            for k in (2, 4): H_('snare', snare(r, f[1]), b, k, 5, .05)
            for k in np.arange(1.5, 5, 1): H_('hat', hat(r, f[2]), b, k, 8, .25)
            for k in (1.75, 3.25): H_('hat', hat(r, f[2]), b, k, 1, .25)
            for k in (2.25, 4.75): H_('click', hat(r, f[2] * .35, .03), b, k, 10, -.4)
        for k in ((1.5, 2.5, 3.5, 4.5) if v == 'c' else (1, 2.5, 3.25, 4.5)): N_('bass', b, k, .45, roots[c], -14)
        if b >= 4:
            for p in chords[c]: N_('pad', b, 1, 3.8, p, -27, -.2)
            for p in chords[c][:2]: N_('quiet', b, 1 if v == 'c' else 1.5, 3.2, p + (17 if v == 'c' else 14), -39, .3)
        if b >= 6:
            for i, (k, p, l) in enumerate(mel):
                if (i + b) % 3: N_('lead', b, k, l, p, -25, .1)
        if b % 2 and b >= 6:
            for k in (1.75, 2.75, 4.25): N_('pluck', b, k, .2, chords[c][int(k) % 3] + 12, -25, -.5)
    m = N; w = bn(r, m, 200, 7000) * 10 ** (-np.zeros(m)); lfo = db(3 * np.sin(2 * np.pi * np.arange(m) / SR * .07)); bg = np.stack([w, .5 * w + .87 * bn(r, m, 200, 7000)], 1) * lfo[:, None] * .008
    d = sum(np.sin(2 * np.pi * q * np.arange(m) / SR * (1 + 0)) for q in (311.7 * 1.02, 527.3, 911.1)) * .0035; bg = bg + d[:, None]
    S['background'] = bg.astype(np.float32); return S, dict(duration=N / SR, grid=[dict(time=T0, bpm=bpm, sure=True)], hits=hits, notes=notes)
if __name__ == '__main__':
    o = sys.argv[1]
    for v, a in dict(c=(3, 124., 32, [33, 29, 36, 31], [(57, 60, 64), (53, 57, 60), (55, 60, 64), (55, 59, 62)], [(1, 76, .4), (1.5, 79, .4), (2, 81, .8), (3.5, 76, .4), (4, 74, .7)], (50, 190, 7000)),
                     d=(8, 129., 32, [31, 34, 27, 29], [(58, 62, 65), (58, 61, 65), (55, 58, 63), (57, 60, 65)], [(1.25, 74, .3), (2, 77, .6), (2.75, 79, .3), (3.5, 82, .6), (4.25, 77, .5)], (47, 215, 8200)),
                     e=(21, 122., 32, [28, 35, 33, 26], [(59, 62, 66), (54, 59, 62), (57, 61, 64), (54, 57, 62)], [(1, 71, .7), (1.75, 74, .4), (2.5, 78, .4), (3, 76, .9), (4.5, 73, .4)], (54, 175, 7600)),
                     f=(34, 126., 32, [32, 37, 30, 35], [(56, 59, 63), (56, 61, 65), (54, 58, 61), (59, 63, 66)], [(1.5, 75, .4), (2, 78, .7), (3, 80, .4), (3.5, 73, .8), (4.5, 78, .4)], (49, 200, 7300))).items():
        S, R = make(v, *a); y = sum(S.values()); g = .95 / abs(y).max(); sf.write(f'{o}/{v}.wav', y * g, SR, subtype='FLOAT'); json.dump(R, open(f'{o}/truth_{v}.json', 'w'))
        np.savez(f'{o}/stems_{v}.npz', **{k: (x * g).astype(np.float32) for k, x in S.items()}); L = lambda x: round(float(10 * np.log10((x ** 2).mean() + 1e-12)), 1); print(v, len(y) / SR, {k: L(x * g) for k, x in S.items()}, 'all', L(y * g))
