"""Takes found sounds out of the recording itself, following each drum hit and each note over time.
Everything is a gain per time-frequency bin on the recording, never below what lies around the sound, never more than the sound's own shape makes plausible."""
import numpy as np, scipy.ndimage as nd, librosa
SR = 44100


def spec(y, n, hop):
    k = np.float32(np.sqrt(2) / np.sqrt((np.hanning(n) ** 2).sum() * n)); return [librosa.stft(c.astype(np.float32), n_fft=n, hop_length=hop, window=np.hanning(n)) * k for c in y]


def back(X, m, n, hop, length):
    k = np.sqrt(2) / np.sqrt((np.hanning(n) ** 2).sum() * n); return np.stack([librosa.istft(x * m, hop_length=hop, window=np.hanning(n), length=length) for x in X]).astype(np.float32) / np.float32(k)


def drums_out(y, hits, lengths, cap=4., n=2048, hop=256, floor_hz={}, tight=False):
    """hits: (time, kind, level dB). lengths: ms per kind. returns the recording without them"""
    X = spec(y, n, hop); P = sum(abs(x) ** 2 for x in X) / 2; T = P.shape[1]; res = P.copy(); kinds = sorted({h[1] for h in hits}); at = {k: [(int(round(h[0] * SR / hop)), 10 ** (h[2] / 10)) for h in hits if h[1] == k] for k in kinds}
    e = np.unique(np.round(np.geomspace(1, n // 2 + 1, 11)).astype(int)); e[0] = 0; loud = []
    for k in kinds:
        h = [(i, g) for i, g in at[k] if 9 < i < T - 8]; loud.append(np.median([P[:, i:i + 6].sum() for i, g in h]) if h else 0)
    for k in [k for _, k in sorted(zip(loud, kinds))][::-1]:
        h = sorted((i, g) for i, g in at[k] if 9 < i < T - 8); K = int(np.clip(lengths[k] / 1000 * SR / hop * 1.5 + 8, 14, 110)); pre = 4
        if len(h) < 4: continue
        starts = np.array([i for i, _ in h])
        def excess(i, j):
            held = np.minimum(np.median(res[:, max(0, i - pre - 6):i - pre + 1], 1), np.median(res[:, j - 1:j + 6], 1) * 4 if j + 6 < T else np.inf)[:, None]
            return np.maximum(0, res[:, i - pre:j] - held)
        def end(q): i = h[q][0]; return int(min(T, i + K, starts[q + 1] - pre if q + 1 < len(h) else T))
        pick = np.unique(np.linspace(0, len(h) - 1, min(80, len(h))).astype(int)); E = np.full((len(pick), P.shape[0], K + pre), np.nan, np.float32)
        for a, q in enumerate(pick):
            x = excess(h[q][0], end(q)) / h[q][1]; E[a, :, :x.shape[1]] = x
        with np.errstate(all='ignore'):
            import warnings; warnings.simplefilter('ignore'); tpl = np.nan_to_num(np.nanmedian(E, 0)); del E
        tpl = nd.uniform_filter(tpl, (3, 3))                             # a noise burst differs bin by bin, its cloud does not
        u = pre + 6; low = int(300 / (SR / n)) if k == 0 else 0; late = min(tpl.shape[1], pre + int(.2 * SR / hop))      # a drum only dies away: what comes later and louder is something else
        for a_, b_, u_ in ((0, low, late), (low, len(tpl), u)):          # a kick's pitch falls, so its low end may still rise for a moment
            if b_ > a_: g_ = np.where(np.arange(tpl.shape[1]) < tpl[a_:b_, :u_].argmax(1)[:, None], np.inf, tpl[a_:b_]); tpl[a_:b_] = np.minimum(tpl[a_:b_], np.minimum.accumulate(g_, 1))
        tpl[:int(np.ceil(floor_hz.get(k, 0) / (SR / n)))] = 0
        tot = tpl.sum()
        for q, (i, g) in enumerate(h):
            j = end(q); x = excess(i, j); t = tpl[:, :x.shape[1]] * g; G = np.ones(len(t))
            for a, b in zip(e[:-1], e[1:]):
                w = t[a:b, :pre + 14]; s = w.sum()
                if s > 1e-4 * tot * g:                                   # this hit's own strength in this band
                    ok = w > .1 * w.max(); G[a:b] = np.clip(np.median(x[a:b, :pre + 14][ok] / w[ok]) * 1.4, .25, 4)
            C = cap * G[:, None] * t
            if tight and k == 0: b = int(130 / (SR / n)); C[:b] = 2 * t[:b]     # a kick is the same every time: more than that at the bottom is a bass note starting with it
            res[:, i - pre:j] -= np.minimum(x, C)
    m = np.sqrt(np.clip(res / (P + 1e-20), 0, 1)); return back(X, m, n, hop, y.shape[1])


def notes_out(y, notes):
    """long and low notes with a long window (sharp in pitch), short ones with a short window (sharp in time)"""
    long_ = lambda q: q['e'] - q['t'] > .3 or q['p'] < 48; nxt = {}
    for q in sorted(notes, key=lambda q: -q['t']): q['next'] = nxt.get(q['p'], 1e9); nxt[q['p']] = q['t']
    for n, part in ((8192, [q for q in notes if long_(q)]), (4096, [q for q in notes if not long_(q)])):
        if part: y = notes_pass(y, part, n)
    return y


def notes_pass(y, notes, n, near_cap=10., hop=512, H=40, ring=.6):
    """notes: dicts with t, e, f0, x (strength of the first partials). follows every partial frame by frame down to what lies beside it"""
    X = spec(y, n, hop); P = sum(abs(x) ** 2 for x in X) / 2; res = P.copy(); df = SR / n; nb, T = P.shape
    for q in sorted(notes, key=lambda q: -q['lv']):
        i0 = max(0, int(q['t'] * SR / hop) - 3 - (n > 4096) * 3); i1 = min(T, int(min(q['e'] + ring, max(q['e'], q['next'] - .02)) * SR / hop) + 1); hold = min(i1, int(q['e'] * SR / hop) + 1) - i0
        if i1 - i0 < 4: continue
        part = []
        for h in range(1, H + 1):
            c = h * q['f0'] / df
            if h * q['f0'] > 16000 or c + 14 > nb: break
            w = min(max(2.2, c * (2 ** (.3 / 12) - 1)), max(2.2, .42 * q['f0'] / df)); a, b = int(round(c - w)), int(round(c + w)) + 1; a = max(0, a)
            side = [np.median(P[max(0, u):v, i0:i1], 0) for u, v in ((a - 5, a - 1), (b + 1, b + 5)) if v > 0 and v > max(0, u)]; fl = nd.median_filter(np.min(side, 0), 5)
            part.append((a, b, fl, np.maximum(0, res[a:b, i0:i1] - fl)))
        if not part: continue
        E = np.stack([x.sum(0) for *_, x in part]); s = np.array([np.median(v[3:max(4, hold - 2)]) for v in E]); w = np.zeros(len(s)); w0 = np.r_[q['x'], np.zeros(max(0, len(s) - len(q['x'])))][:len(s)]
        for h in range(len(s)):                                          # a partial far stronger than its neighbours belongs to something else too
            near = [s[k] for k in range(max(0, h - 2), min(len(s), h + 3)) if k != h]; w[h] = min(s[h], 6 * np.exp(np.mean(np.log(np.array(near) + 1e-13)))) if h and near else s[h]
        env = np.median((E / (w[:, None] + 1e-13))[np.argsort(-w)[:4]], 0); env = np.minimum(env, 30)
        low = np.inf                                                     # after the note ends: only while it keeps dying away
        for t in range(max(1, hold), len(env)):
            low = min(low, env[t - 1]); 
            if env[t] > 1.6 * low + .02 or env[t] < .003: env[t:] = 0; break
        S = np.log(nd.uniform_filter1d(E, 3, axis=1) + 1e-13)
        for h, (a, b, fl, x) in enumerate(part):                         # a partial far above its neighbours is partly something else: leave that part
            ix = [k for k in (h - 2, h - 1, h + 1, h + 2) if 0 <= k < len(part)]; lim = near_cap * np.exp(S[ix].mean(0)) if h and ix else np.inf
            res[a:b, i0:i1] -= x * np.minimum(1, lim / (E[h] + 1e-20)) * (env > 0)
    m = np.sqrt(np.clip(res / (P + 1e-20), 0, 1)); return back(X, m, n, hop, y.shape[1])
