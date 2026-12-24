"""Test tracks with glides: python made_glide.py outdir. 'g' for developing, 'h' kept aside. Truth: settled notes, and where a pitch only passes."""
import sys, json, numpy as np, soundfile as sf, made_with_background as M
SR = M.SR; db = M.db
def sing(r, pts, H, slope, vib=None, att=.01, rel=.06):
    """pts: (time, pitch) corners, straight in between"""
    n = int((pts[-1][0] + rel * 3) * SR); t = np.arange(n) / SR; p = np.interp(t, [a for a, _ in pts], [b for _, b in pts])
    if vib: p = p + vib * np.sin(2 * np.pi * 5.6 * t) * np.minimum(1, t / .15)
    ph = np.cumsum(440 * 2 ** ((p - 69) / 12)) / SR; x = sum(h ** -slope * np.sin(2 * np.pi * h * ph + r.uniform(0, 6.28)) for h in range(1, H + 1) if 440 * 2 ** ((p.max() - 69) / 12) * h < 16000)
    e = np.minimum(1, t / att) * np.where(t > pts[-1][0], np.exp(-(t - pts[-1][0]) / rel * 3), 1); e[-300:] *= np.linspace(1, 0, 300); return x * e
def build(seed, bpm, roots, chords, f, voc):
    S, R = M.make('c', seed, bpm, 32, roots, chords, [], f); r = np.random.default_rng(seed + 50); ib = 60 / bpm; N = len(S['kick']); g = np.zeros((N, 2), np.float32); b8 = np.zeros((N, 2), np.float32); R['glides'] = []; R['vibrato'] = []
    def put(y, x, t, lv): i = int(t * SR); m = min(len(x), N - i); y[i:i + m] += x[:m, None] * db(lv)
    def phrase(y, name, t, parts, H, sl, lv, vib=None):
        """parts: ('hold', pitch, s) or ('slide', s)"""
        pts = []; q = 0.
        for k, p in enumerate(parts):
            if p[0] == 'hold':
                pts += [(q, p[1]), (q + p[2], p[1])]; e = dict(sound=name, time=round(t + q, 4), held=round(p[2], 3), pitch=p[1]); R['notes'].append(e); q += p[2]
                if vib: R['vibrato'].append(e)
            else: a, c = parts[k - 1][1], parts[k + 1][1]; R['glides'].append([round(t + q, 4), round(t + q + p[1], 4), a, c]); q += p[1]
        put(y, sing(r, pts, H, sl, vib), t, lv)
    T = lambda b, k: .5 + (b * 4 + k - 1) * ib
    for b in range(6, 32):
        if b % 16 in (14, 15): continue
        a, c, d = voc[b % len(voc)]; k = b % 4
        if k == 0: phrase(g, 'slide', T(b, 1), [('hold', a, .35), ('slide', .45), ('hold', c, .5)], 16, 1., -25)
        if k == 1: phrase(g, 'slide', T(b, 1.5), [('hold', c, .3), ('slide', .15), ('hold', a, .3), ('slide', .3), ('hold', d, .35)], 16, 1., -25)
        if k == 2: phrase(g, 'slide', T(b, 1), [('hold', a, .25), ('slide', 1.1), ('hold', a + 5, .3)], 16, 1., -25)
        if k == 3: phrase(g, 'slide', T(b, 1), [('hold', c, .9)], 16, 1., -25, vib=.35); phrase(g, 'slide', T(b, 3.5), [('hold', d, .5)], 16, 1., -25, vib=.25)
        if b % 4 == 2: phrase(b8, 'bass8', T(b, 3), [('hold', roots[b % 4] + 12, .3), ('slide', .4), ('hold', roots[b % 4] + 19, .3)], 8, 1.4, -15)
    S['slide'] = g; S['bass8'] = b8; return S, R
if __name__ == '__main__':
    o = sys.argv[1]
    for v, a in dict(g=(5, 125., [33, 29, 36, 31], [(57, 60, 64), (53, 57, 60), (55, 60, 64), (55, 59, 62)], (50, 190, 7000), [(76, 79, 74), (72, 76, 69), (74, 79, 72)]), h=(13, 131., [30, 35, 28, 33], [(54, 57, 61), (54, 59, 62), (56, 59, 64), (57, 61, 64)], (52, 205, 7900), [(73, 78, 71), (69, 73, 76), (78, 74, 73)])).items():
        S, R = build(*a); y = sum(S.values()); g = .95 / abs(y).max(); sf.write(f'{o}/{v}.wav', y * g, SR, subtype='FLOAT'); json.dump(R, open(f'{o}/truth_{v}.json', 'w')); np.savez(f'{o}/stems_{v}.npz', **{k: (x * g).astype(np.float32) for k, x in S.items()}); print(v, len(R['glides']), 'glides', len(R['vibrato']), 'vibrato')
