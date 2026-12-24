"""Many short made-up house and techno tracks with random sounds, patterns, filters, drive, echo, room and pumping, only to teach the note model.
python made_many.py outdir first last"""
import sys, json, numpy as np, soundfile as sf, scipy.signal as ss
from concurrent.futures import ProcessPoolExecutor
SR = 44100; db = lambda x: 10 ** (np.asarray(x, float) / 20)
SCALES = [(0, 2, 3, 5, 7, 8, 10), (0, 2, 3, 5, 7, 9, 10), (0, 2, 4, 5, 7, 9, 11), (0, 1, 3, 5, 7, 8, 10), (0, 3, 5, 7, 10), (0, 2, 4, 5, 7, 9, 10)]


def noise(r, n, lo, hi):
    m = max(n, 16384); f = np.fft.rfftfreq(m, 1 / SR); x = np.fft.irfft(np.fft.rfft(r.standard_normal(m)) * ((f > lo) & (f < hi)), m); return x[:n] / x.std()


def patch(r, role):
    """a random synth sound: overtone recipe, filter that moves, envelope, detune, vibrato"""
    H = int(r.choice([1, 3, 8, 20, 40])) if role == 'bass' else int(r.choice([2, 6, 12, 24, 40])); h = np.arange(1, H + 1); kind = r.choice(['saw', 'square', 'pulse', 'tri', 'organ', 'bell', 'mixed'])
    a = {'saw': 1 / h, 'square': (h % 2) / h, 'pulse': abs(np.sin(np.pi * h * r.uniform(.1, .4))) / h, 'tri': (h % 2) / h ** 2., 'organ': np.isin(h, [1, 2, 3, 4, 6, 8, 10]) * r.uniform(.1, 1, H), 'bell': r.uniform(0, 1, H) ** 2 / h ** .5, 'mixed': r.uniform(.05, 1, H) / h}[str(kind)].astype(float)
    if r.random() < .15 and H > 2: a[0] *= r.uniform(.05, .4)             # a weak lowest partial, as in many basses and stabs
    long = dict(bass=(.15, .8), chord=(.1, 6), lead=(.1, 1.5), arp=(.05, .4), pad=(3, 20))[role]
    return dict(a=a, inh=r.uniform(0, 4e-4) * (kind == 'bell'), dec=np.exp(r.uniform(*np.log(long))), sus=r.choice([0, 0, r.uniform(.2, .9)]), att=r.uniform(.001, .01) if role != 'pad' else r.uniform(.03, .4), rel=np.exp(r.uniform(np.log(.01), np.log(.4))),
                cut=np.exp(r.uniform(np.log(300), np.log(9000))), cutenv=r.uniform(0, 3.5), cutdec=np.exp(r.uniform(np.log(.04), np.log(.8))), slope=r.choice([12, 24]), res=r.uniform(0, 9), voices=int(r.choice([1, 1, 2, 3, 5])), det=r.uniform(3, 18), vib=r.uniform(0, .25) if role in ('lead', 'pad') and r.random() < .4 else 0, sub=r.uniform(.3, 1) if role == 'bass' and r.random() < .15 else 0)


def play(r, s, f0, dur, bright, slide=None):
    """slide: (from how many semitones away, seconds)"""
    n = int((dur + s['rel'] * 1.5 + .02) * SR); t = np.arange(n) / SR; bend = 2 ** (slide[0] * np.maximum(0, 1 - t / slide[1]) / 12) if slide else 1; x = np.zeros((n, 2)); fc = s['cut'] * bright * 2 ** (s['cutenv'] * np.exp(-t[::64] / s['cutdec']))
    env = np.minimum(1, t / s['att']) * (s['sus'] + (1 - s['sus']) * np.exp(-t / s['dec'])) * np.where(t > dur, np.exp(-(t - dur) / s['rel'] * 3), 1); env[-200:] *= np.linspace(1, 0, 200)
    for v in range(s['voices']):
        c = 0 if s['voices'] == 1 else s['det'] * (2 * v / (s['voices'] - 1) - 1); ph = 2 * np.pi * np.cumsum(f0 * 2 ** (c / 1200) * bend * 2 ** (s['vib'] * np.sin(2 * np.pi * 5.5 * t) / 12)) / SR; y = np.zeros(n)
        for h, a in enumerate(s['a'], 1):
            f = f0 * h * np.sqrt(1 + s['inh'] * h * h)
            if a < 1e-3 or f > 16000: continue
            u = f / fc; g = 1 / (1 + u ** (s['slope'] / 6)) * (1 + db(s['res']) * .5 * np.exp(-(np.log2(u) / .3) ** 2)); y += a * np.repeat(g, 64)[:n] * np.sin(ph * f / f0 + r.uniform(0, 6.28))
        p = 0 if s['voices'] == 1 else .7 * (2 * v / (s['voices'] - 1) - 1); x += y[:, None] * np.sqrt([1 - p, 1 + p])
    if s['sub']: x += s['sub'] * np.sin(ph / 2)[:, None]
    return x * env[:, None] / np.sqrt(s['voices']) / np.sqrt((s['a'] ** 2).sum() + .01)


def drums(r):
    f1 = r.uniform(42, 62); n = int(.4 * SR); t = np.arange(n) / SR; k = np.sin(2 * np.pi * np.cumsum(f1 + r.uniform(80, 250) * np.exp(-t / r.uniform(.01, .04))) / SR) * np.exp(-t / r.uniform(.05, .16)) + noise(r, n, 2000, 8000) * np.exp(-t / .004) * .06
    b = r.uniform(170, 240); s = r.uniform(.05, .3) * np.sin(2 * np.pi * b * t) * np.exp(-t / .04) + noise(r, n, r.uniform(500, 1500), 10000) * np.exp(-t / r.uniform(.02, .07)) * .2
    hh = noise(r, n, r.uniform(5000, 8000), 16000) * np.exp(-t / r.uniform(.008, .03)) * .1; oh = noise(r, n, r.uniform(5000, 8000), 16000) * np.exp(-t / r.uniform(.05, .12)) * .1
    pf = r.uniform(180, 700); pc = np.sin(2 * np.pi * pf * t * (1 + .1 * np.exp(-t / .01))) * np.exp(-t / r.uniform(.015, .06)) * .25; return dict(kick=k, snare=s, hat=hh, open=oh, perc=pc)


def make(seed):
    r = np.random.default_rng(1000 + seed); bpm = float(r.choice([r.uniform(118, 130), r.uniform(118, 130), r.uniform(85, 160)])); ib = 60 / bpm; bars = int(np.ceil(36 / (4 * ib))); N = int((bars * 4 * ib + 1) * SR); T0 = r.uniform(.05, .6); mix = {}; notes = []; root = int(r.integers(0, 12)); sc = SCALES[r.integers(len(SCALES))]
    deg = lambda d, base: base + root + 12 * (d // len(sc)) + sc[d % len(sc)]
    prog = [int(v) for v in r.choice([0, 0, 2, 3, 4, 5, 6], 4)]; prog = prog[:1] * 4 if r.random() < .25 else prog
    def add(name, x, t):
        y = mix.setdefault(name, np.zeros((N, 2))); i = int(t * SR); m = min(len(x), N - i)
        if m > 0: y[i:i + m] += x[:m] if x.ndim == 2 else x[:m, None]
    def note(name, s, b, st, ln, p, vel, sw):
        t = T0 + (b * 4 + st / 4 + (sw if st % 2 else 0)) * ib; g = r.uniform(-2, 2) + vel
        if t + .05 > N / SR or not 24 <= p <= 104: return
        d = ln * ib / 4; q = last.get(name, p); last[name] = p; sl = (q - p, min(d * .6, porta[name])) if porta.get(name) and q != p and abs(q - p) < 13 else None
        add(name, play(r, s, 440 * 2 ** ((p - 69) / 12), d, bright[name](b), sl) * db(g), t); c = sl[1] if sl and sl[1] > .09 else 0      # a long slide is not a note: the note is where it settles
        if d - c > .05: notes.append(dict(sound=name, time=round(t + c, 4), held=round(d - c, 3), pitch=int(p)))
    porta = {}; last = {}; more = seed >= 32; sw = r.choice([0, 0, r.uniform(0, .07)]); lev = {}; bright = {}; roles = ['bass'] * (r.random() < .92) + list(r.permutation(['chord', 'pad', 'lead', 'arp', 'chord', 'lead']))[:int(r.integers(1, 5))]
    for k, role in enumerate(roles):
        nm = f'{role}{k}'; s = patch(r, role); porta[nm] = r.uniform(.02, .25) if more and role in ('bass', 'lead') and r.random() < .25 else 0; a, b_ = r.uniform(.4, 1.5, 2); w = r.uniform(4, 16); bright[nm] = lambda b, a=a, b_=b_, w=w: a + (b_ - a) * (.5 - .5 * np.cos(2 * np.pi * b / w)); lev[nm] = dict(bass=-5, chord=-10, pad=-14, lead=-11, arp=-13)[role] + r.uniform(-8, 3)
        starts = np.sort(r.choice(16, int(r.integers(2, 9)), False)); starts = {'bass': starts if r.random() < .6 else np.array([2, 6, 10, 14]), 'arp': np.arange(0, 16, int(r.choice([1, 1, 2, 3]))), 'pad': np.array([0])}.get(role, starts); on = lambda b, q=int(r.choice([1, 1, 2, 4])), o=int(r.integers(0, 2)): (b // 4 + o) % q == 0 or q == 1
        steps = [int(v) for v in r.integers(0, 3 if role == 'bass' else 8, 32)]; lens = [float(v) for v in r.choice([.5, 1, 1, 2, 3], 16)]; vo = [int(v) for v in r.choice([0, 2, 4, 6, 7, 8], int(r.integers(2, 6)), False)]; base = dict(bass=int(r.choice([24, 36, 36])), chord=int(r.choice([48, 60])), pad=int(r.choice([48, 60])), lead=int(r.choice([60, 72])), arp=int(r.choice([48, 60, 72])))[role]; per = int(r.choice([1, 2])); octs = r.random() < .4
        for b in range(bars):
            if not on(b): continue
            d = prog[b % 4]
            for i, st in enumerate(starts):
                L = min(lens[i % 16] if role != 'pad' else 15.5, (starts[i + 1] if i + 1 < len(starts) else 16) - st + (0 if role in ('bass', 'lead', 'arp') else 1)); L = max(.4, L * .92)
                if role == 'bass': note(nm, s, b, st, L, deg(d + (steps[i] * 2 if r.random() < 1 and steps[i] and not octs else 0), base) + 12 * (octs and i % 2), 0, sw)
                elif role in ('chord', 'pad'): [note(nm, s, b, st, L, deg(d + v, base), 0, sw) for v in vo]
                elif role == 'arp': note(nm, s, b, st, L, deg(d + vo[(i + 0) % len(vo)], base), 0, sw)
                else: note(nm, s, b, st, L, deg(steps[i + 16 * (b % per)], base), 0, sw)
    if more and r.random() < .25:                                         # a riser: heard, but never a note
        s = patch(r, 'pad'); s['cut'] = 6000; L = 4 * ib * int(r.choice([1, 2, 4])); f0 = 440 * 2 ** ((r.uniform(45, 65) - 69) / 12); lev['sweep'] = r.uniform(-24, -12)
        for b in range(int(r.integers(0, 4)), bars - 4, 8): add('sweep', play(r, dict(s, sus=1., vib=0), f0 * 2 ** (r.uniform(1, 2.5)), L, 1., (-r.uniform(12, 30), L)), T0 + b * 4 * ib)
    D = drums(r)
    if more and r.random() < .5:
        n = int(.6 * SR); t = np.arange(n) / SR; f = r.uniform(80, 260); D['perc'] = np.sin(2 * np.pi * np.cumsum(f * (1 + r.uniform(0, .6) * np.exp(-t / .02))) / SR) * np.exp(-t / r.uniform(.04, .15)) * .5
    hits = []; dn = lambda k, b, st, g: (hits.append([round(T0 + (b * 4 + st / 4 + (sw if st % 2 else 0)) * ib, 4), k]), add('drum_' + k, D[k] * db(g + r.uniform(-1, 1)), T0 + (b * 4 + st / 4 + (sw if st % 2 else 0)) * ib)); four = r.random() < .8; hats = np.sort(r.choice(16, int(r.integers(3, 12)), False)); pcs = np.sort(r.choice(16, int(r.integers(0, 5)), False)); use = r.random(3) < [.95, .85, .6]
    if r.random() < .93:
        for b in range(bars):
            for st in ((0, 4, 8, 12) if four else (0, 6, 10)) if b % 16 != 15 else (): use[0] and dn('kick', b, st, 0)
            for st in (4, 12): use[1] and dn('snare', b, st, -3)
            for st in hats: dn('hat', b, st, -4)
            for st in (2, 6, 10, 14): use[2] and dn('open', b, st, -5)
            for st in pcs: dn('perc', b, st, -5)
    out = np.zeros((N, 2)); kt = np.array([T0 + (b * 4 + k) * ib for b in range(bars) for k in range(4)]); tt = np.arange(N) / SR; duck = np.ones(N)
    if r.random() < .5:
        dp, rl = r.uniform(.2, .8), r.uniform(.08, .25)
        for k in kt: i = int(k * SR); m = min(N - i, int(ib * SR)); duck[i:i + m] = 1 - dp * np.exp(-np.arange(m) / SR / rl)
    ir = np.stack([noise(r, int(1.5 * SR), 200, 7000) for _ in (0, 1)], 1) * np.exp(-np.arange(int(1.5 * SR)) / SR / r.uniform(.08, .5))[:, None]; ir /= np.sqrt((ir ** 2).sum(0))
    rms = lambda x: np.sqrt((x ** 2).mean() + 1e-12)
    for nm, x in mix.items():
        if nm.startswith('drum'): out += x * dbd if (dbd := r.uniform(.5, 1)) else 0; continue
        act = abs(x).max(1) > 1e-4; x = x / (np.sqrt((x[act] ** 2).mean()) + 1e-9) * db(lev[nm]) * .8
        if r.random() < .35: g = r.uniform(1, 5) / (abs(x).max() + 1e-9); x = np.tanh(x * g) / g
        if r.random() < .5 and 'bass' not in nm: x = x + ss.fftconvolve(x, ir, axes=0)[:N] * db(r.uniform(-22, -6))
        if r.random() < .3 and 'bass' not in nm:
            e = int(ib * SR * r.choice([.5, .75, 1.])); fb = r.uniform(.2, .5); g = r.uniform(.2, .5)
            for k in range(1, 5): y = np.zeros_like(x); y[e * k:] = x[:-e * k]; x = x + g * fb ** (k - 1) * (y[:, ::-1] if k % 2 else y) if k == 1 else x
        out += x * duck[:, None]
    out += np.stack([noise(r, N, 100, 12000) for _ in (0, 1)], 1) * db(r.uniform(-75, -38)); out /= abs(out).max() / r.uniform(1, 2.5); out = np.tanh(out) * .9; return out, bpm, T0, notes, hits


ONLY = 'truth' in sys.argv      # write the truth again for sound files that are already there


def one(a):
    o, k = a; y, bpm, T0, notes, hits = make(k); n = f'{o}/syn{k:03d}'; old = json.load(open(n + '.truth.json')) if ONLY else None; assert not ONLY or all(q in old['notes'] for q in notes); notes = old['notes'] if ONLY else notes; ONLY or sf.write(n + '.wav', y.astype(np.float32), SR, subtype='FLOAT'); json.dump([dict(time=T0, bpm=bpm, sure=True)], open(n + '.grid.json', 'w')); json.dump(dict(notes=notes, hits=hits), open(n + '.truth.json', 'w')); return k, round(bpm), len(notes), sorted({q['sound'] for q in notes})


if __name__ == '__main__':
    with ProcessPoolExecutor(4) as x:
        for v in x.map(one, [(sys.argv[1], k) for k in range(int(sys.argv[2]), int(sys.argv[3]))]): print(*v, flush=True)
