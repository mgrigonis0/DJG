"""Pitches that hold or slide, found as whole rows of overtones moving together, and taken out along their own path."""
import numpy as np, scipy.ndimage as nd
from cancel import spec, back, SR
N, HOP = 4096, 512
STEP = .2                                                                # semitones


def find_lines(y, lo=50, hi=88, voices=3, thr=7.5, minlen=9, H=14):
    X = spec(y, N, HOP); P = sum(abs(x) ** 2 for x in X) / 2; P = P[:1500]; nb, T = P.shape; df = SR / N
    fl = nd.median_filter(P[:, ::4], (31, 1)); fl = np.repeat(fl, 4, 1)[:, :T]; ref = np.percentile(P.sum(0), 95) * 1e-7
    L = np.clip(10 * np.log10((P + ref) / (fl + ref)), 0, 24).astype(np.float32); L[1:-1] = np.maximum(L[1:-1], np.maximum(L[:-2], L[2:]) - 3); del P
    grid = np.arange(lo, hi, STEP); f0 = 440 * 2 ** ((grid - 69) / 12) / df; w = .88 ** np.arange(H); out = []
    B = np.round(f0[:, None] * np.arange(1, H + 1)).astype(int); Bh = np.round(f0[:, None] * (np.arange(1, H + 1) - .5)).astype(int); ok = (B < nb) * w; okh = (Bh < nb) * w; B = np.minimum(B, nb - 1); Bh = np.minimum(Bh, nb - 1)
    path = []                                                            # (time, pitch, score) per voice
    for v in range(voices):
        s = np.zeros((len(grid), T), np.float32); cnt = np.zeros((len(grid), T), np.int8)
        for h in range(H):
            a = L[B[:, h]]; s += (a * ok[:, h, None] - .7 * L[Bh[:, h]] * okh[:, h, None]).astype(np.float32); cnt += ((a > 7) & (B[:, h, None] < nb - 1)) if h < 6 else 0
        s /= ok.sum(1)[:, None]; s[cnt < 4] = 0; s = nd.uniform_filter1d(s, 3, axis=1)
        k = s.argmax(0); val = s.max(0); path.append((grid[k], val))
        for h in range(1, 26):                                           # its overtones are explained: the next voice must have its own
            b = np.round(f0[k] * h).astype(int); g = (b < nb - 3) & (val > thr * .7); t = np.flatnonzero(g)
            for d in (-2, -1, 0, 1, 2): L[b[t] + d, t] = 0
    # follow each pitch from frame to frame through whichever voice carries it
    alive, done = [], []
    for t in range(T):
        c = [(p[t], q[t]) for p, q in path if q[t] > thr]; used = set(); keep = []
        for l in alive:
            j = min((j for j in range(len(c)) if j not in used and abs(c[j][0] - l['p'][-1]) < .65), key=lambda j: abs(c[j][0] - l['p'][-1]), default=None)
            if j is not None: used.add(j); l['t'].append(t); l['p'].append(c[j][0]); l['s'].append(c[j][1]); keep.append(l)
            elif t - l['t'][-1] < 4: keep.append(l)
            else: done.append(l)
        alive = keep + [dict(t=[t], p=[p], s=[q]) for j, (p, q) in enumerate(c) if j not in used]
    out = []
    for l in done + alive:
        if len(l['t']) < minlen: continue
        t = np.arange(l['t'][0], l['t'][-1] + 1); p = np.interp(t, l['t'], nd.median_filter(np.array(l['p']), 5, mode='nearest')); out.append(dict(i=t, p=p, s=float(np.mean(l['s']))))
    return out


def lines_out(y, lines, H=45, near_cap=10.):
    X = spec(y, N, HOP); P = sum(abs(x) ** 2 for x in X) / 2; res = P.copy(); nb, T = P.shape; df = SR / N
    for l in sorted(lines, key=lambda l: -l['s'] * len(l['i'])):
        t = np.arange(max(0, l['i'][0] - 3), min(T, l['i'][-1] + 5)); f = 440 * 2 ** ((np.interp(t, l['i'], l['p']) - 69) / 12) / df; slope = abs(np.gradient(f)) if len(f) > 1 else 0 * f; parts = []
        for h in range(1, H + 1):
            c = f * h; w = np.minimum(np.maximum(2.2, c * (2 ** (.3 / 12) - 1)) + 3 * slope * h, np.maximum(2.2, .42 * f))
            if c.max() + 14 > nb or c.max() * df > 15000: break
            R = int(np.ceil(w.max())) + 5; o = np.arange(-R, R + 1)[:, None]; ix = np.clip(np.round(c).astype(int) + o, 0, nb - 1); inside = abs(ix - c) <= w; q = P[ix, t]
            up = np.where((ix - c > w + .5) & (ix - c < w + 5), q, np.nan); dn = np.where((c - ix > w + .5) & (c - ix < w + 5), q, np.nan)
            import warnings; warnings.simplefilter('ignore'); fl = nd.median_filter(np.nan_to_num(np.nanmin([np.nanmedian(up, 0), np.nanmedian(dn, 0)], 0)), 5)
            ex = np.maximum(0, res[ix, t] - fl) * inside; parts.append((ix, ex))
        if not parts: continue
        E = np.stack([e.sum(0) for _, e in parts]); S = np.log(nd.uniform_filter1d(E, 3, axis=1) + 1e-13)
        for h, (ix, ex) in enumerate(parts):
            k = [j for j in (h - 2, h - 1, h + 1, h + 2) if 0 <= j < len(parts)]; lim = near_cap * np.exp(S[k].mean(0)) if h and k else np.inf; np.subtract.at(res, (ix, np.broadcast_to(t, ix.shape)), np.where((ix > 0) & (ix < nb - 1), ex * np.minimum(1, lim / (E[h] + 1e-20)), 0))
    m = np.sqrt(np.clip(res / (P + 1e-20), 0, 1)); return back(X, m, N, HOP, y.shape[1])


def notes_of(lines, minlen=.08):
    """a line as notes: a new note where the pitch settles on another key; sliding is kept as its path"""
    out = []; dt = HOP / SR
    for l in lines:
        p = nd.median_filter(l['p'], 9, mode='nearest'); k = np.round(p).astype(int); cut = [0] + [i for i in range(1, len(k)) if k[i] != k[i - 1]] + [len(k)]; seg = [[a, b] for a, b in zip(cut[:-1], cut[1:])]
        long_ = [s for s in seg if (s[1] - s[0]) * dt >= minlen] or [[0, len(k)]]; long_[0][0] = 0; long_[-1][1] = len(k)
        for a, b in zip(long_[:-1], long_[1:]): a[1] = b[0] = (a[1] + b[0]) // 2
        for a, b in long_:
            if (b - a) * dt >= minlen:
                q = l['p'][a:b]; out.append(dict(t=float(l['i'][a] * dt), e=float(l['i'][a] * dt + (b - a) * dt), p=int(round(np.median(q))), slide=float(np.percentile(q, 95) - np.percentile(q, 5)), s=l['s'], path=q[::4]))
    return out


def overtones_out(y, notes, near=.1, tol=.2, H=16):
    """single held tones that are left: taken out only where they fit an overtone of a sound already found close by in time. The rest stays"""
    X = spec(y, N, HOP); P = sum(abs(x) ** 2 for x in X) / 2; nb, T = P.shape; df = SR / N; hi = 1400; Q = P[:hi]
    fl = np.repeat(nd.median_filter(Q[:, ::4], (31, 1)), 4, 1)[:, :T]; pk = (Q == nd.maximum_filter(Q, (5, 1))) & (Q > 12 * fl) & (Q > np.percentile(P.sum(0), 95) * 1e-7)
    pk[:4] = False; lab, n = nd.label(nd.binary_dilation(pk, np.ones((3, 1), bool)), np.ones((3, 3), int)); obj = nd.find_objects(lab); res = P.copy(); took = 0
    st = np.array([q['t'] for q in notes]); en = np.array([q['e'] for q in notes]); f0 = np.array([q['f0'] for q in notes])
    for k, (a, b) in enumerate(obj):
        if b.stop - b.start < 7 or a.stop - a.start > 12: continue
        m = (lab[a, b] == k + 1) & pk[a, b]; i, t = np.nonzero(m); i = i + a.start; t = t + b.start
        L, C_, R_ = [np.log(Q[np.clip(i + d, 0, hi - 1), t] + 1e-20) for d in (-1, 0, 1)]; f = float(np.median(i + .5 * (L - R_) / (L - 2 * C_ + R_ - 1e-9))) * df
        on = (st - near < b.stop * HOP / SR) & (en + near > b.start * HOP / SR); r = f / f0[on]; h = np.round(r)
        if not ((h >= 1) & (h <= H) & (abs(12 * np.log2(np.maximum(r, 1e-3) / np.maximum(h, 1))) < tol)).any(): continue
        took += 1; tt = np.arange(max(0, b.start - 3), min(T, b.stop + 3)); c = int(round(f / df)); u, v = max(0, c - 3), c + 4; res[u:v, tt] = np.minimum(res[u:v, tt], fl[u:v, tt])
    return back(X, np.sqrt(np.clip(res / (P + 1e-20), 0, 1)), N, HOP, y.shape[1]), took, n
