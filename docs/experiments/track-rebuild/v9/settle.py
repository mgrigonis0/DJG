"""Which parts of a pitch hold still, and which only pass by. Glides are taken out of the sound but never written down."""
import numpy as np
SR = 44100
DT = 512 / SR


def settled(p, slow=1.8, win=12, least=7):
    """p: pitch in semitones every 512 samples. Runs [a, b) in which it settles. A frame is settled when some 140 ms around it goes nowhere:
    vibrato swings back within that time, a slide does not."""
    n = len(p); ok = np.zeros(n, bool); w = min(win, n)
    if w < 4: return []
    k = np.arange(w) - (w - 1) / 2; k = k / (k ** 2).sum()
    for i in range(n - w + 1):
        x = p[i:i + w]; m = np.median(x)
        if abs(k @ x) / DT < slow: ok[i:i + w] |= abs(x - m) < .5
    key = np.full(n, -999); e = np.flatnonzero(np.diff(np.r_[0, ok, 0])); out = []
    for a, b in zip(e[::2], e[1::2]):                                    # within a still stretch, a jump to another key starts another note
        c = a
        while c < b:
            m = np.median(p[c:c + w]); far = np.flatnonzero(abs(p[c:b] - m) > .75); d = c + far[0] if len(far) and far[0] > 0 else b if not len(far) else c + 1
            if d - c >= least: out.append((c, d))
            c = d
    return out


OFF = np.arange(-15, 16) * .1


def follow(P, df, f0, i, j):
    """how far the pitch near f0 is from f0, frame by frame, in semitones, and how much better that fits than standing still"""
    H = [h for h in range(1, 13) if h * f0 * 1.1 < min(9000, (P.shape[0] - 2) * df)]; c = f0 * 2 ** (OFF[:, None] / 12) * np.array(H) / df
    a, b = max(0, int(c.min()) - 1), int(c.max()) + 3; Q = 10 * np.log10(P[a:b, i:j] + 1e-14); lo = np.floor(c).astype(int) - a; fr = (c - np.floor(c))[..., None]
    v = Q[lo] * (1 - fr) + Q[lo + 1] * fr; v = v - v.min(0, keepdims=True); w = .9 ** np.arange(len(H)) * np.where(np.arange(len(H)) % 2, .4, 1); S = (np.minimum(v, 24) * w[None, :, None]).sum(1) / w.sum()      # odd partials count more: the even ones may be a held note an octave up
    n = S.shape[1]; pen = .3 * (np.arange(31)[:, None] - np.arange(31)[None]) ** 2; D = S[:, 0].copy(); bk = np.zeros((31, n), int)
    for t in range(1, n): z = D[None] - pen; bk[:, t] = z.argmax(1); D = z.max(1) + S[:, t]
    k = np.zeros(n, int); k[-1] = D.argmax()
    for t in range(n - 1, 0, -1): k[t - 1] = bk[k[t], t]
    return OFF[k], S[k, np.arange(n)] - S[15]


def passing(q, P4, P8):
    """looks at one found note: ('still', t, e), or ('glide', path) when its pitch never settles on its key"""
    P, df = (P8, SR / 8192) if q['p'] < 45 else (P4, SR / 4096); i = max(0, int(q['t'] / DT) + 1); j = min(P.shape[1], int(q['e'] / DT))
    if j - i < 5: return 'still', q['t'], q['e'], None
    o, better = follow(P, df, q['f0'], i, j); n = len(o); k = np.arange(n) - (n - 1) / 2; far = abs(o) > .15
    if not far.any() or np.ptp(o) < .3 or better[far].mean() < .4: return 'still', q['t'], q['e'], o
    if n <= 18:                                                          # short: one straight line through it says whether it travels
        b = k @ o / (k @ k); fit = 1 - ((o - o.mean() - b * k) ** 2).sum() / ((o - o.mean()) ** 2).sum(); glide = abs(b) / DT > 2.2 and fit > .8 and abs(b) * n > .3
        if glide: return 'glide', q['t'], q['e'], o
        if n <= 12: return 'still', q['t'], q['e'], o
    r = [(a, b) for a, b in settled(o) if abs(np.median(o[a:b])) < .6]
    if not r: return 'glide', q['t'], q['e'], o
    a, b = max(r, key=lambda r: r[1] - r[0]); a = 0 if a < 5 else a; b = len(o) if len(o) - b < 5 else b      # up to 50 ms of sliding in or out is part of any played note
    return 'trim' if a or b < len(o) else 'still', q['t'] if a == 0 else (i + a) * DT, q['e'] if b == len(o) else (i + b) * DT, o


def straight(o):
    """how far a straight line through the path travels, in semitones, and how much of the movement it explains"""
    k = np.arange(len(o)) - (len(o) - 1) / 2; b = k @ o / (k @ k)
    return abs(b) * len(o), 1 - ((o - o.mean() - b * k) ** 2).sum() / (((o - o.mean()) ** 2).sum() + 1e-9)


def unstable(q, P2, P4, rest=None):
    """a short sung or bent sound that is never on a pitch. Heard with a short and with a longer window, because another sound close by
    can bend one of the two but seldom both. Only steadiness counts here: a steady note that is off the key stays. rest: length left after trimming"""
    n = q['e'] - q['t']
    if q['p'] < 51: return False                                           # bass: a kick under it bends what is measured
    if rest is not None and rest < .16 and rest < .7 * n: return True      # it slides about for longer than it then holds still
    if n > .25: return False
    r = []
    for P, w in ((P2, 2048), (P4, 4096)):
        i, j = int(q['t'] / DT) - 8, int(q['e'] / DT) + 9
        if i < 0 or j > P.shape[1] or j - i < 19: return False
        o, better = follow(P, SR / w, q['f0'], i, j); c = o[8:-8]; x, y = o[:3].mean(), o[-3:].mean()
        if n < .18 and x * y < 0 and min(abs(x), abs(y)) > .4 and straight(o)[1] > .8 and better[8:-8].mean() > .3: return True      # one long slide that crosses this key on its way from one side to the other
        r.append((np.std(c), (abs(c) < .3).mean(), *straight(o[6:-6]), better[8:-8].mean()))
    (s2, on2, far2, fit2, b2), (s4, on4, far4, fit4, b4) = r
    if min(s2, s4) > .15 and max(on2, on4) < .6 and min(b2, b4) > 1: return True            # wavers in both
    if min(far2, far4) > .6 and min(fit2, fit4) > .7 and min(b2, b4) > .5: return True      # slides in both
    return (far2 > 1 and fit2 > .8 and on4 < .6) or (far4 > 1 and fit4 > .8 and on2 < .5)   # slides in one, and the other is not on the key either
